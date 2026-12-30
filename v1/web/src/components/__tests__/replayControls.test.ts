import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  renderReplayControls,
  type ReplayControlsCallbacks,
  type ReplayControlsState,
} from "../replayControls.ts";

function makeCallbacks(onToggleRevealTruth: (enabled: boolean) => void): ReplayControlsCallbacks {
  return {
    onTogglePlay: () => {},
    onRestart: () => {},
    onStepDelta: () => {},
    onScrub: () => {},
    onAxisModeChange: () => {},
    onSpeedChange: () => {},
    onToggleCompressIdle: () => {},
    onToggleSyncCamera: () => {},
    onToggleRevealTruth,
    onResetCameras: () => {},
  };
}

describe("renderReplayControls", () => {
  it("disables Reveal Truth checkbox when hasHiddenTruth is false and escapes labels", () => {
    const listeners = new Map<string, (ev: { target: { checked: boolean } }) => void>();
    const fakeContainer = {
      innerHTML: "",
      querySelector(selector: string) {
        return {
          addEventListener(event: string, fn: (ev: { target: { checked: boolean } }) => void) {
            listeners.set(`${selector}:${event}`, fn);
          },
        };
      },
      querySelectorAll() {
        return [];
      },
    } as unknown as HTMLElement;

    let toggled = 0;
    const state: ReplayControlsState = {
      playing: false,
      axisMode: "time",
      speed: 1,
      compressIdle: true,
      syncCamera: true,
      revealTruth: true,
      hasHiddenTruth: false,
      cursor: 0,
      maxCursor: 1000,
      cursorLabel: `<img src=x onerror="alert(1)"> & 'raw'`,
      idleSavedLabel: `<script>xss()</script>`,
    };

    renderReplayControls(fakeContainer, state, makeCallbacks(() => { toggled++; }));

    assert.match(
      fakeContainer.innerHTML,
      /<input type="checkbox" id="rc-reveal-truth" disabled \/>/,
    );
    assert.ok(!fakeContainer.innerHTML.includes("<script>"));
    assert.ok(!fakeContainer.innerHTML.includes("<img "));
    assert.ok(fakeContainer.innerHTML.includes("&lt;script&gt;xss()&lt;/script&gt;"));
    assert.ok(
      fakeContainer.innerHTML.includes(
        "&lt;img src=x onerror=&quot;alert(1)&quot;&gt; &amp; &#39;raw&#39;",
      ),
    );

    const changeFn = listeners.get("#rc-reveal-truth:change");
    assert.ok(changeFn);
    const fakeInput = { checked: true };
    changeFn({ target: fakeInput });
    assert.equal(fakeInput.checked, false);
    assert.equal(toggled, 0);
  });
});
