# E7 Portrait v2

The file **E7-Portrait-Qwen4-v2.gguf** contains the complete learned changes for the card app. Size is 12,480,928 bytes. SHA-256 is `64e010ebfba39f090478f95cfd62f2721ba564f15fb424917a115ce6a447ce09`.

The GGUF contains two low-rank updates to Qwen's output projection combined at unit strength and two small visual networks stored in extra metadata. Its tensor rank is 24, including five zero-padded columns. The frozen base and vision encoder are separate. Model revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` is pinned in the app. Download these [upstream files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) on demand, or let the app use existing local copies.

| Component | Bytes | Source |
|---|---:|---|
| Trained GGUF | 12,480,928 | Included with the app |
| UD-IQ3_XXS shard 1 | 17,214,963,808 | Hugging Face |
| UD-IQ3_XXS shard 2 | 11,520,258,240 | Hugging Face |
| BF16 projector | 902,822,144 | Hugging Face |

## Portrait planner v11 preview

This build packages the existing E7 Portrait v2 adapter and the r2 body-part segmentation model. The latter predicts background, hair, face, eyes, mouth, skin, clothing, accessories and effects. The new scene, large-form and eye-colour options run after or alongside these models on CPU. The planner changes do not retrain the Qwen model. The scene colour and outline proposals can misclassify narrow gaps or bright highlights. The eye-colour pass cannot correct misplaced eyes.

## Sketch planner v6

The Windows app combines this adapter with external anime facial landmark models, a contour guide, an editable shape optimizer and a local visual review. The planner is implemented in the app. It does not change the adapter weights. The 130 layers are an upper limit. The app can export a companion card with fewer layers.

v6 adds joint refinement: a differentiable copy of the kit renderer adjusts all layers together, fills unused slots and exchanges weak layers. It also uses the Glow shape from kit v2026.12.17.1. None of this changes the model weights. On 9 test portraits at Balanced quality, with seed 42, the judge score rose from 85.6 to 87.8 (higher on all 9). The mean color error fell from 12.3 to 10.5 out of 255. The time went from 85 to 88 seconds. Without Glow (older kit) the same step still helps, but less.

## Layer ranking v1

The separate file `layer-retention-v1.json` contains a small, CPU-trained neural network. It takes 13 features describing a visible layer, including the actual change when it is hidden, region, structure and boundary errors. The model helps sort candidates for pruning or reassignment.

Training used 4,485 visible layer examples from nine construction exercises and the Kita card. The program generated varied partial stacks, perturbed some shapes and inserted unwanted patches. On 800 visible layer examples from variants of a different card, Psyche, the model classified 683 correctly (85.4 percent). Always predicting the majority class scored 68.5 percent. The test measures distinguishing retained layers from artificial additions. It involves a single underlying held-out card, so it gives limited evidence about real portrait quality. The runtime keeps or rejects changes by rendering them against the user's reference.

The ranker is separate from the GGUF adapter. This revision did not retrain the Qwen vision encoder or the full base model. The ranker training script expects the separate private exercise set under `E7_TRAINING_ENGINE`. All training and regular generation run locally.

## Compatibility

**E7 Card Studio** reads the learned networks and uses both Qwen adaptations. The adapter can be imported directly with **Import model**. The CPU native optimizer and the card tool's external kit are required to create editable art.

**Unsloth Studio** recognizes the GGUF as a Qwen4 adapter. Pair it with the specified base and projector for visual use. Studio applies the low-rank tensors. The shape classifiers, native optimizer, validation and file export belong to the desktop app. Loading the adapter alone in chat will not reproduce that workflow. Use this adapter specifically for the card tasks. The three visual output rows can bias ordinary A/B/C answers. Disable it for general chat.

## Scope of training

The original 35 text examples teach layer serialization and construction. The new eye-band head is fitted on frozen Qwen4 features from 99 labeled images with 12 development images. All poses and crops of a source used in development were kept separate from training. The broader shape model incorporates card-region textures from 51 uploads, with three uploads reserved for development. The second shape head was trained on native masks and local partial-layer exercises. Video textures supply background variation for synthetic overlays. Video geometry was never treated as exact layer data.

On a held-out set of 130 rendered layer changes from the Psyche card, the combined ranking put the correct native shape first 74 times and in its first three 108 times. These are isolated change patches, an easier task than fitting an entire scene. The visual band head got 10 of 12 development examples correct. On six complete references it selected the middle third every time. Five were labeled middle. Use manual eye priority on unusually cropped or angled faces. Small details, facial proportions, shading and thin strokes still need visual review.

Training used samples from [dimsum4sale's tutorials](https://www.youtube.com/@dimsum4sale/videos), labeled local studies, kit examples and programmatically generated pairs. No footage or user references are embedded in this release.
