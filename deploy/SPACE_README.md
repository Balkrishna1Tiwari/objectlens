---
title: Objectlens Open-Vocabulary Search
emoji: 🔭
colorFrom: purple
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: agpl-3.0
short_description: Search photos by describing an object, not naming a class
---

# Objectlens

Search a photo collection by **describing** an object rather than naming a class.

YOLO11 proposes regions, CLIP embeds each crop, and FAISS ranks them against
your text. The detector's 80 COCO classes are shown for reference but never used
for ranking, which is what makes the vocabulary open: `something you drink from`
returns wine glasses and bowls, and no COCO class covers that idea.

Indexed here: 30 COCO val2017 images, 151 object crops, 512-dimensional CLIP
embeddings. Search takes about 13 ms.

Source, including the torch-vs-ONNX parity check and the honest finding that
ONNX Runtime's CPU provider was *slower* than torch on this hardware while
CoreML was 2.2x faster on inference alone:
https://github.com/Balkrishna1Tiwari/objectlens

Built by [Balkrishna Tiwari](https://www.linkedin.com/in/balkrishna-tiwari-204431249).
