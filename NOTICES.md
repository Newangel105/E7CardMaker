# Components and distribution notes

This is an unofficial fan project. It has no affiliation with Epic Seven, Smilegate, Super Creative, STOVE, E7gear, Qwen or Unsloth.

## Model

The app includes original trained deltas and two small shape networks in `E7-Portrait-Qwen4-v2.gguf`. Qwen base shards and the BF16 image projector remain separate. They come from [Unsloth on Hugging Face](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), which lists the Apache 2.0 license. See Apache-2.0.txt. The model was adapted for text formatting, a three-way portrait positioning question and native shape suggestions. It can make mistakes.

Construction exercises were informed by [dimsum4sale's profile-card tutorials](https://www.youtube.com/@dimsum4sale/videos). Samples were used locally for study and training. Video frames, example portraits, the user's references and existing cards are excluded from the release. Rights in reference material remain with their owners.

## Card compatibility

[E7gear's license](https://github.com/E7gear/e7-profilecard/blob/main/LICENSE) permits personal, non-commercial use and limits redistribution. No part of the E7gear kit is included in this archive. At setup, choose your copy of the original Windows ZIP or download it from the official release. The app verifies the ZIP and extracts the original English kit files it needs locally. The license is saved alongside those files. No game client automation is included.

## Additional pretrained networks

The portable app includes a [DeepGHS anime face detector](https://huggingface.co/deepghs/anime_face_detection/tree/784dc4c0bb692351ddcdbe6131a050b17d3025d5) and a [hysts HRNet model](https://huggingface.co/hysts/anime-face-detector-hrnetv2/tree/9b3435248b26aeb82e2a8578fe9d86d5d57158af) converted locally from safetensors to ONNX. Their model repositories specify MIT. See the licenses directory. The character mask comes from [ToonOut](https://huggingface.co/joelseytre/toonout) (Matteo Muratori and Joël Seytre, MIT), a fine-tune of [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) (Zheng Peng et al., MIT), in the ONNX export published at [sprited/birefnet-toonout-onnx](https://huggingface.co/sprited/birefnet-toonout-onnx/tree/2ded6fe6063fe146b7b30d8b4cfc5636df322525) (MIT; SHA-256 7bf24163…506c). These pretrained networks were not trained as part of this project. The installed model checksums are recorded in models.sha256.

The body-part map (`parts-r2.onnx`) was trained for this project. Its encoder starts from [SmilingWolf/wd-convnext-tagger-v3](https://huggingface.co/SmilingWolf/wd-convnext-tagger-v3/tree/d39e46de298d27340111b64965e20b8185c407e6) (ConvNeXt-Base, Apache-2.0; see Apache-2.0.txt). It was fine-tuned with a new decoder on part labels drawn over anime episode frames from [BangumiBase](https://huggingface.co/BangumiBase) previews. Those frames remain the property of their studios. They were used locally for training only and are not part of the release. Only the trained weights ship.

## Runtime components

- ONNX Runtime 1.32.0 for Windows, CPU build. See its MIT license and third-party notices under licenses.

- [llama.cpp](https://github.com/unslothai/llama.cpp) and ggml, Unsloth Windows build b13171-mix-b01aa90, MIT. See llama-license.txt.
- Python 3.12.10, NumPy 2.4.4, Pillow 12.2.0 and PyInstaller 6.21.0 have notices under licenses.
- The Windows build uses dynamically linked Qt, PySide6 and Shiboken 6.12.0. See the [Qt source archive](https://download.qt.io/archive/qt/6.12/6.12.0/), [Qt for Python sources](https://download.qt.io/official_releases/QtForPython/pyside6/) and the included LGPL v3 and GPL v3 texts. The libraries are separate files and can be replaced with compatible builds. Reverse engineering to debug changes to those libraries is permitted. Preserve notices, source availability and applicable library terms when distributing the application.
- The application source and new model weights carry no open-source licence: © Newangel105, all rights reserved. They are published so people can download and try the app for personal use. Third-party licenses cover their respective components.
