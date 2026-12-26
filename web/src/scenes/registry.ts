import "./sokoban.ts";
import "./cube.ts";
import "./bridge_lab.ts";
import "./sudoku.ts";
import "./minesweeper.ts";
import "./freecell.ts";
import "./klotski.ts";
import "./tangram.ts";
import "./blackbox.ts";
import "./bridges.ts";
import "./loopy.ts";
import "./dominosa.ts";
import "./guess.ts";
import "./pattern.ts";
import "./flip.ts";
import "./pegs.ts";
import "./kakuro.ts";
import "./yinyang.ts";
import "./marble_run.ts";
import "./atomix.ts";
import "./rush_hour.ts";
import "./baba_is_you.ts";

export {
  createSceneRenderer,
  hasSceneRenderer,
  listRegisteredScenes,
  registerScene,
  type CameraPreset,
  type GameSceneRenderer,
  type SceneRendererFactory,
} from "./registryBase.ts";
