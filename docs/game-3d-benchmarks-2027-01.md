# Game and 3D asset benchmarks — January 2027

Which benchmarks measure how well a language model makes games and 3D assets, which
of them cover enough of our models, and which still have room at the top? Measured
against the **235 models** in `llm.json`. Snapshot 2027-01-01.

> **Outcome.** Eleven columns were added beside `gamedevbench`, which was the only one
> before: AA-3D v2, MineBench, four Design Arena boards, GameAtlas, Hy3DUniverse, the two
> halves of the LLM 3D Worlds Arena, and BlenderWorld. All twelve make up a new derived
> index, **OpenBench Game & 3D** (`game_3d_index`), which ranks 70 models. Weights and
> reasons are in the README, "Game & 3D Index".

## Collected

"Tracked" counts our models with a score, with the open-weight ones in brackets.

| Benchmark | What the model makes | Scored by | Tracked | Top five |
| --- | --- | --- | --- | --- |
| [Design Arena](https://www.designarena.ai/leaderboard/code/game-dev) Game Dev | an HTML game, one answer | public votes | 65 (51) | 1614, 1530, 1479, 1424, 1407 |
| Design Arena 3D | a 3D scene or object in HTML, one answer | public votes | 63 (49) | 1578, 1522, 1480, 1468, 1439 |
| [MineBench](https://minebench.ai/leaderboard) | a voxel build | public votes, blind | 31 (17) | 2271, 2182, 2152, 2072, 2071 |
| [AA-3D v2](https://artificialanalysis.ai/evaluations/aa-3d) | an interactive three.js scene, as an agent | recruited panel, blind | 20 (7) | 1360, 1280, 1260, 1245, 1220 |
| Design Arena Blender | a Blender model, as an agent | public votes | 19 (5) | 1575, 1419, 1370, 1358, 1357 |
| Design Arena Godot | a Godot game, as an agent | public votes | 18 (10) | 1527, 1355, 1315, 1286, 1272 |
| [GameAtlas](https://allspark-research.github.io/GameAtlas/) | meshes, rigs, UVs, animation, scenes | code | 13 (8) | 63.9, 60.4, 56.5, 55.9, 49.8 |
| [LLM 3D Worlds Arena](https://huggingface.co/spaces/3d-arena/llm-3d-worlds-arena) Blender | a 3D world as a GLB file | public votes, blind | 12 (7) | 1301, 1281, 1255, 1136, 1054 |
| LLM 3D Worlds Arena three.js | the same worlds | public votes, blind | 11 (7) | 1384, 1320, 1179, 1049, 991 |
| [Hy3DUniverse](https://gpz12138.github.io/hy3duniverse/) | assets, scenes, interactive content in Three.js, Blender, Unreal | tests and a language model | 8 (3) | 79.9, 62.7, 52.6, 50.2, 42.9 |
| [BlenderWorld](https://blenderworld.github.io/) | Blender projects | a language model | 7 (6) | 67.7, 65.7, 60.6, 59.7, 47.7 |
| [GameDevBench](https://waynechi.com/gamedevbench/) | changes to Godot projects | engine tests | 6 (4) | 70.6, 63.7, 58.0, 38.4, 20.7 |

None is saturated. On the four with a ceiling of 100 the best score is 79.9 or lower. The
vote-based ones have no ceiling, and the first and fifth models are 140 to 390 points
apart.

## How much they say that the others do not

Spearman correlations on shared models:

| Pair | ρ | Models |
| --- | --- | --- |
| Design Arena Game Dev and 3D | 0.98 | 63 |
| MineBench and Design Arena Game Dev | 0.94 | 28 |
| AA-3D and Design Arena 3D | 0.94 | 17 |
| AA-3D and MineBench | 0.92 | 12 |
| Design Arena Blender and Game Dev | 0.76 | 19 |
| Design Arena Godot and Game Dev | 0.64 | 18 |
| GameAtlas and Design Arena Game Dev | 0.58 | 10 |
| the two halves of the Worlds Arena | 0.83 | 11 |
| AA-3D and Coding index | 0.93 | 20 |

The one-answer Design Arena boards are one signal measured twice. GameAtlas and the Godot
board differ most from the rest. Pairs with fewer than about ten models are only hints.

## Looked at and not collected

| Benchmark | Why not |
| --- | --- |
| [VoxelBench](https://voxelbench.ai/) | 49 models, but its terms do not allow copying its data in bulk by automated means without asking first. Worth an email |
| Design Arena's own site | Its terms rule out automated reading. The ratings are read from OpenRouter's public catalogue instead |
| [CADGenBench](https://huggingface.co/spaces/HuggingAI4Engineering/CADGenBench) | 1,555 submissions that rank harnesses, not models: runs labelled as a GPT-5.6 Sol baseline score anywhere from 0.41 to 0.54. The maintainers' own completed baselines are from June 2026 |
| [SCADBench](https://scadbench.com/) | OpenSCAD objects, blind votes. 19 models, none newer than February 2026, and 5 of them tracked |
| [UnityBench-Mini3D](https://arxiv.org/abs/2610.35980) | 21 models on 77 Unity tasks, tested in the engine, so the best of the rest. But one frozen table, and the harness moves DeepSeek V4 Flash from 38.7 to 65.0. Revisit if a board with one harness appears |
| [3DCodeBench](https://arxiv.org/abs/2606.01057) | 12 models from the first half of 2026 |
| [3DHarnessBench](https://arxiv.org/abs/2609.06535) | rebuilds given objects; one paper table of 8 models on objects and 4 on characters |
| [3D GameDev Arena](https://arxiv.org/abs/2611.24073) | 4 configurations |
| [3AGameFactory-GameBench](https://arxiv.org/abs/2612.01413) | 5 models, no overall score |
| [WorldBench](https://arxiv.org/abs/2610.10622) | 5 models, one prompt |
| [Parametric CAD Bench v3](https://arxiv.org/abs/2611.02659) | 13 systems, each a model in its own agent; one paper table |
| [Text2CAD-Bench](https://arxiv.org/abs/2605.18430) | its board's newest models are GPT-5.2 and Claude 4.5 Sonnet |
| BenchCAD | 8 models on llm-stats |
| [3JSBench](https://3jsbench.com/) | 13 models, 6 tracked, still in beta |
| [OpenGameEval](https://github.com/Roblox/open-game-eval) | 7 rows, nearly all models we do not track |
| [SWE-Game](https://benchmarklist.com/benchmarks/swe_game/) | 6 models |
| [GameXpert-Bench](https://benchmarklist.com/benchmarks/gamexpert_bench/) | 15 models, none newer than Claude Opus 5's generation |
| GameEngineBench, V-GameGym, P3D-Bench | set aside after a first look, not examined in depth |
| Arena's 3D board | not in Arena's public dataset yet. If it appears there, it is one `Board` entry in `fetch_arena.py` |
| Design Arena's Three.js and SVG boards | 6 tracked models; 2D illustration |

## Method

Model names were matched through the reviewed mapping files. GPT models in "Pro" mode were
left unmapped, since that is another configuration. Scores on the vote-based boards move
daily, so the numbers above are a snapshot. MineBench needs 500 votes per entry and the
Worlds Arena a 95% interval of at most 200 points.
