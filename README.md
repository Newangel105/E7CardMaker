# E7 Card Studio for Windows · v12

Turn an image into editable Epic Seven profile-card shapes. All generation runs locally on CPU. The output is a draft that you can refine. Complex portraits can lose fine lines, smooth shading and small details.

## Download

Get the app from the [Releases page](https://github.com/Newangel105/E7CardMaker/releases): download **E7-Card-Studio-Windows-x64.zip** (about 1.2 GB, Windows 10 or 11, 64-bit), extract the whole folder and open **E7 Card Studio.exe**. `SHA256SUMS.txt` on the release page lists the checksums. The E7gear kit is not included: the app asks for it on first use (see Start below), and you import the finished `card.json` with [E7gear's card tool](https://github.com/E7gear/e7-profilecard/releases).

The **Portrait options** (scene extras, face and hair shapes, eye colour) are experimental and off until you switch them on.

## Licence

No open-source licence: © Newangel105, all rights reserved. You may download and run the app for your own personal use. The source is published so you can see how it works; copying, redistributing or reusing the code or the trained models needs permission. Third-party components keep their own licences, listed in [NOTICES.md](NOTICES.md) and the `licenses` folder. This is an unofficial fan project, not affiliated with Epic Seven, Smilegate, Super Creative, STOVE or E7gear.

## New in v12

- **One background colour from the scene.** The background is now a single solid palette colour taken from the picture (a blue sky stays blue, a black background stays black), and shapes that covered it are given back to the character.
- **Black-and-white pictures stay black and white.** Manga pages and greyscale art use only black, white and grey, so no colour stains appear.

## Start

1. Start with **E7-Card-Studio-Windows-x64.zip**. Extract the entire folder and open **E7 Card Studio.exe**. Keep the `_internal` folder next to it.
2. On first use, select the original E7gear ZIP or choose **Download kit**. The app verifies the [official Windows kit v2026.12.17.1](https://github.com/E7gear/e7-profilecard/releases/tag/v2026.12.17.1) before it uses the renderer. The kit is for personal, non-commercial use. Kit v2026.12.15.4 still works, but it lacks the Glow shape. The app offers the upgrade once.
3. **E7 Portrait v2** is already included. The small shape networks can run immediately. For Qwen, the app checks the existing Hugging Face cache first. **Set up Qwen4** downloads the exact base and vision projector from [Unsloth on Hugging Face](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) with permission. The three files total 29.64 GB. A stopped transfer can resume. New files are checked against SHA-256.
4. Choose or drop a JPG, PNG or WebP. Use **Frame face** for an optional portrait crop or zoom and drag to adjust it. **Sketch** lets you inspect the contour guide at no layer cost. Double-click between the eyes for manual priority. Reset clears the crop. Select **Qwen4 + shape model** to return to automatic priority.
5. Pick Draft, Balanced or Fine, then **Generate card**. The layer budget can go up to 130. Fine tests more candidate designs. Processing time depends on CPU, memory, model mode and image complexity. Allow several minutes for Balanced on a desktop CPU. Comparing extra layouts adds time.
6. **View files** opens the verified result folder. Each run creates a new folder under Pictures → E7 Cards by default. Import `card.json` into the [E7gear card tool](https://github.com/E7gear/e7-profilecard/releases). A card with Glow layers needs E7ProfileCard v2026.12.17.1 or later; the app warns when it uses them. The app does not interact with the game.

## Portrait options

Open **Portrait options** in the top bar. The settings are saved on this computer when you select **Save options**. Start with one change at a time and keep the seed the same to compare two runs. **Reset** followed by **Save options** restores the standard planner and seed 42. The optional passes are experimental. They apply to new portraits with 35 or more layers.

- **Match the scene colour** adds extra checks on top of the standard one-colour background: it looks for sky in the openings between hair strands and below the jaw. Use “keep background” in Art direction to retain the scene.
- **Compare face and hair shapes** tries a separate layout with a single jaw shape, larger fills and tapered locks. It needs at least 63 layers. The original layouts remain in the comparison. The extra pass can be skipped on flat art or when the face or hair map is uncertain. **View stages** shows a second row and the export contains `layouts.png` whenever an extra layout was tried.
- **Check eye colour** compares the current colours with two palette fits, protects nearby features and leaves the geometry unchanged. The model can mistake brows and lashes for iris pixels.
- **Generation seed** changes the starting arrangement of shapes. Use the same image, crop, options, quality and seed for a repeatable comparison.

## How the planner spends the budget

For a new portrait, leave **Art direction** empty for the automatic plan. Optional keywords include face, eyes, hair, skin, silhouette, background and lightning. "Keep background" and "keep effects" switch off the character focus described below. Try “ignore lightning, focus on eyes and hair”. The local phrase matcher reports the terms it understands. It cannot reliably separate all effects or understand arbitrary instructions.

1. The app builds a contour guide across the entire cropped image. It uses a pretrained face detector and 28 landmark positions when available. They help locate the jaw, eyes, eyebrows and mouth. These are separate from the Qwen adapter.
2. The first construction pass fits the full composition and checks coarse error across 294 cells. It can extend this pass up to about 54 percent of its available shapes. Broad regions of a flat color along the frame can share a backing layer. Some flat exterior arcs can be traced with paired shapes. Complex scenes may still have missing outlines.
3. The next pass fits the expression, major hair edges and remaining contours. The budget adjusts for landmark confidence. The optimizer penalizes edges through smooth regions and tests reallocating low-impact layers. A batch is kept only if the combined loss decreases. This is a numerical estimate of resemblance.
4. **View stages** opens the sequence of intermediate renders. **Review** shows suggested areas to inspect, with paired crops and layer numbers. A flagged edge can be intentional. The review estimates local effects of hiding a shape. Deleting that layer can damage another part of the drawing.

5. **Joint refinement** then adjusts every layer at once: position, size, angle, color and opacity. Earlier passes place one shape at a time and never revisit it. This step uses a differentiable copy of the kit renderer. It fills any unused layer slots. It then removes a few of the weakest layers, regrows them where they help more, and keeps the exchange only if the whole card improves. A seam penalty discourages new edges in smooth areas of the image.
6. The card's judge compares the refined card with the constructed one. If any category drops more than `maximum_drop` allows, the app retries once and protects that category: a stronger seam penalty for smoothness, or more weight on the face or hair. If the retry also fails, the constructed card is kept. `plan.json` and `report.json` record the decision.

7. **Character focus** gives the layers spent on scenery and effects back to the character. The card is first built from the untouched image. A character mask ([ToonOut](https://huggingface.co/joelseytre/toonout)) then sorts each layer by where its visible area lands. Background layers become one flat color, or none when the card's own canvas color separates from the outline. In **Qwen4 + shape model** mode, Qwen is asked whether the image has fire, lightning or glow effects. If it does, the layers that draw them are removed too, and the surrounding skin and clothing colors stand in for what the effect covered. The freed layers are refitted to the face, hair, skin and body. The judge must accept the result. Type "keep background" or "keep effects" in **Art direction** to turn either part off. On 9 test portraits this lowered the error on the character by 12 percent; the two fire images had spent 40 and 52 of their 130 layers on flames.

   A **body-part map** (`parts.py`, `models/parts-r2.onnx`, about 2 s on the CPU) checks both masks. It marks each pixel as background, hair, face, eyes, mouth, skin, clothing, accessory or effects. It was trained for this app on hand-labelled anime frames. Anything it calls character is kept even where ToonOut missed it, such as a black sleeve against a dark background. Fire is removed only where the map also sees background or effects, so fire-lit skin and mouths stay. On the 9 test portraits, scored against hand-corrected part labels, the error on the character fell from 10.15 to 9.03 and the judge's mean rose from 79.9 to 82.4 (better on 7 of 9). Shaded's sleeve error dropped from 54.5 to 1.9, and wide's skin error from 22.3 to 11.5. Set `E7_PARTS=0` to turn the map off.

The complete portrait plan runs on fresh cards with at least 28 layers. Joint refinement and reallocation are available from 35 layers. Small budgets and existing cards use direct fitting. The sketch is a guide derived from the image. Only the native card layers appear in the export.

## Review rules

The judge checks the result of joint refinement on every fresh portrait with at least 35 available layers. The older review agents (grouping matching paints, recovering contours, replacing strokes, dropping weak shading) are off by default since v6. After joint refinement they added about 0.1 points for 20 percent more time, and the layers they freed went unused. Set the environment variable `E7_REVIEW=1` to run them. A trained layer ranker orders their candidates. Its predictions never authorize deleting a layer by themselves.

Click **Review** after generation to compare local crops and suspected layer numbers. In `quality.json`, the `construction_passes` list records the proposed designs. Each check records what it proposed and whether the app kept the change. The raw comparison score increases with reference similarity. The review image shows 100 minus the score, so a lower error is better for that same input. These scores are useful for comparing alternatives from the same crop. They cannot establish artistic quality, exact likeness or human approval.

The app reads `quality-rules.json` beside the EXE at the start of each job. The default priorities are 35 for the silhouette and large forms, 25 for facial identity, 15 for hair, 15 for color and 10 for avoiding stray edges. Adjust the weights in a text editor. Relative weights are normalized automatically. `maximum_drop` protects each measured category against visible regressions during joint refinement and review. `tie_points` favors fewer layers only when scores are close. The game limit remains 130. The app uses regional approximations, so small defects can escape the checks.

## Model and outputs

- **Import model** accepts an E7 Portrait v2 GGUF with embedded shape heads. A copy is saved under `%LOCALAPPDATA%\E7CardStudio\models`. The app remembers your choice. A general-purpose GGUF lacks the shape heads.
- **Shape model only** uses both trained shape networks with local image analysis. It needs no Qwen files. **Mark the eyes manually** uses the position you provide.
- **Refine card** starts from a shape-only card or a saved `checkpoint.json`. Use the same image and crop. Cancel stops the worker. If it has written a checkpoint, it can be reopened this way. Text-bearing projects stay untouched.
- `card.json` contains native editable layers. `layers.csv` lists the layer settings. Check the 840 × 1240 and 378 × 558 previews and `comparison.png`. The report records timing, model mode, verification and image comparisons. The comparison includes the reference crop. Share only the files you intend to share.
- For fresh portraits, see `sketch.png`, `silhouette.png`, `stages.png`, `plan.json` and `layer-audit.csv`. The latter lists visible coverage and the estimated cost of hiding each layer individually. Negative values are possible. Layer numbers start at 1. Stage counts show the construction process before later pruning or exchanges.
- `review.png` and `review.json` locate likely extra edges, missing contours and color errors. The review uses image measurements, including a comparison with individual layers hidden. It runs locally. A model cannot guarantee a good likeness.
- When a smaller version passes the checks, `compact/card.json` and its own previews are saved beside the full export. Look in `compact/comparison.json` for the layer numbers removed and measured differences at both sizes. Tiny details can still change. Keep the full version until you compare them.
- The adapter updates Qwen's output projection. Qwen suggests an eye region. The local shape networks rank candidate primitives. A CPU search fits native mask geometry, palette, order and opacity. The app reloads the JSON, validates it and verifies a fresh render against the exported PNG. A valid file can still need visual edits.

## System and offline use

Windows x64, AVX2 and FMA CPU required. Tested on Windows 11 with 32 GB RAM. Qwen uses memory-mapped files and is slower on machines with limited free memory. No CUDA requirement. If Qwen fails, switch to shape-only mode. Plug in an existing snapshot with the `E7_BASE` environment variable or place a `Qwen4` directory beside the EXE. Its root should contain `mmproj-BF16.gguf` and the `UD-IQ3_XXS` subdirectory with both model shards. `upstream.json` lists the exact paths, sizes and checksums. Setup also recognizes the matching Hugging Face model cache.

The portable build is unsigned. Use a release from a source you trust and compare the checksum before running. For component and usage information see [NOTICES.md](NOTICES.md). No source images, tutorial frames, cache contents or project history are required in the release.

## Building the app

For a source build, use Python 3.12 x64 on Windows with the pinned packages in `requirements.txt`. Copy the six files in the portable folder's `_internal/models` directory to `models` in the source folder. The four ONNX networks, the layer ranker and the adapter are required for the full build. Set `E7_LLAMA` to the matching Unsloth llama.cpp tree with the CPU DLLs in `build/bin/Release`. The development build used Unsloth's Windows x64 release `b13171-mix-b01aa90`. The bindings check the llama and mtmd DLL hashes. For a different runtime, review the ABI before changing the bindings. Rebuild both kernels (`fit_score.dll` and `joint.dll`) with `python fit_build.py` and the Studio LLVM toolchain or set `E7_LLVM` to the folder containing clang.exe and lld-link.exe.

Run `python launch.py` for development or `python build_windows.py` to generate the Windows folder. Keep the applicable licenses and notices with any distributed build. Training footage and training scripts are separate from the desktop source.
