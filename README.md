# Objectlens

**Search a photo collection by describing an object, not by naming a class.**

```
index:   image -> YOLO11 regions -> pad + crop -> CLIP embed -> FAISS
search:  text  -> CLIP embed -> cosine over crops -> ranked objects
```

**Live demo:** _(link added after deploy)_

## The design decision that matters

A detector has a closed vocabulary. YOLO11 trained on COCO knows 80 nouns, and
`something you drink from` is not one of them.

So the detector is used as a **class-agnostic region proposer**. It answers
*where are the objects*, and nothing more. Its class labels are carried through
for display and for an optional filter, but **they never enter the ranking.**
CLIP answers *what does this look like*, and because CLIP maps text and images
into one space, the query vocabulary is open.

That split is the whole project. It means the system can retrieve things it was
never trained to name:

| query | top results | COCO class for the query? |
|---|---|---|
| `something you drink from` | wine glass, bowl, wine glass | none exists |
| `a person skiing in the snow` | three skiing scenes | "person" + "skis", separately |
| `a cat lying down` | three cats, correct | "cat", but not the pose |
| `a laptop computer` | laptop, 0.311 cosine | "laptop" |

Measured on the demo corpus: 30 images, 151 indexed crops, **13 ms per search**.

## Two details that change the results

**Crops are padded by 12% before embedding.** A tight crop strips the context
CLIP depends on - a cropped handbag with no person around it stops matching
"person carrying a bag". Too much padding pulls in neighbouring objects instead.

**Queries are wrapped as captions.** CLIP was trained on captions, not bare
nouns, so `a photo of a red truck` sits closer to the image distribution than
`red truck`. The wrapper is applied in code rather than asking users to phrase
queries like captions.

**Tiny detections are dropped, not indexed.** A 12x9 crop upsampled to CLIP's
224x224 input is mostly interpolation artefact, and it returns confident
nonsense. Below 24px on the short side, a detection is discarded - 12 of 163 on
the demo corpus.

## Torch vs ONNX Runtime

Parity first. A faster backend that finds different objects is not faster, it is
different, so the benchmark matches every torch detection to an ONNX detection
at an IoU floor of 0.70 and requires the same class.

| | value |
|---|---|
| torch detections matched | **48 / 50 (96.0%)** |
| mean IoU of matched pairs | **0.9852** |
| class mismatches | **0** |

The two unmatched detections are extra boxes ONNX produced, from my NMS
implementation differing slightly from the one Ultralytics hides inside
`predict()`. Exporting to ONNX means owning letterboxing and NMS yourself, which
is the point - both paths are now explicit and auditable.

Then latency, measured end-to-end and inference-only **separately**, because
mixing them is how a 2.2x inference win gets reported as an end-to-end one:

| backend | p50 | p90 | mean |
|---|---|---|---|
| torch (end-to-end) | **32.0 ms** | 38.7 ms | 32.2 ms |
| ONNX, CPU provider (end-to-end) | 36.6 ms | 38.8 ms | 37.5 ms |

| execution provider | p50, inference only |
|---|---|
| CPUExecutionProvider | 36.4 ms |
| **CoreMLExecutionProvider** | **16.4 ms (2.22x)** |

**ONNX Runtime was slower than torch here - 0.87x.** That is not the result the
exercise was expected to produce, and it is the honest one: on Apple Silicon
with a 10.7 MB model, torch's CPU path is already well optimised and there is no
graph-level win to collect. The gain appears once a hardware-specific execution
provider is used, where CoreML is **2.22x** the CPU provider on inference alone.

The useful conclusion is that an ONNX export is worth doing for portability, for
dropping the torch dependency from a serving image, and for reaching providers
like CoreML or TensorRT - not for a free speedup on the machine you developed on.

```bash
make bench     # parity + latency, writes reports/benchmark.json
```

## Running it

```bash
make install
make index      # fetches 30 COCO val2017 images, detects, embeds, indexes
make serve      # http://localhost:7872
make test       # 21 passed
make bench      # torch vs ONNX, needs `make export` first
```

Point it at your own photos instead:

```bash
cp ~/photos/*.jpg data/images/
make index
```

### Configuration

| Variable | Default | Notes |
|---|---|---|
| `DETECT_BACKEND` | `torch` | or `onnx` |
| `ONNX_PROVIDERS` | `CPUExecutionProvider` | comma-separated, e.g. `CoreMLExecutionProvider,CPUExecutionProvider` |
| `DETECTOR_WEIGHTS` | `yolo11n.pt` | any Ultralytics detect weights |
| `SEGMENTER_WEIGHTS` | `yolo11n-seg.pt` | used when masks are requested |
| `CLIP_MODEL` | `openai/clip-vit-base-patch32` | any CLIP on the Hub |
| `CONF_THRESHOLD` / `IOU_THRESHOLD` | 0.25 / 0.45 | detector NMS |
| `CROP_PADDING` | 0.12 | context added around each crop |
| `MIN_CROP_PIXELS` | 24 | smaller detections are discarded |

## API

```bash
curl -s localhost:7872/api/search -H 'content-type: application/json' \
  -d '{"query":"something you drink from","k":3}' | jq
```

```json
{
  "query": "something you drink from",
  "indexed_objects": 151,
  "results": [
    {"object_id": 88, "image": "000000002431.jpg", "similarity": 0.2616,
     "detector_class": "wine glass", "box": [304, 0, 430, 211]}
  ],
  "ms": 13
}
```

`GET /api/image/{name}?boxes=x1,y1,x2,y2;...` returns the image with results
drawn - best match bright, the rest dimmed rather than hidden, so a false
negative stays visible. `GET /api/crop/{object_id}` returns one crop.
`GET /api/health` reports corpus and model state.

Image paths are resolved against the index, not the filesystem, so a traversal
like `../../etc/passwd` is a 404 rather than a file read.

## Layout

```
olens/
  config.py     settings for the two models, separately
  detect.py     letterbox, torch backend, ONNX backend with explicit NMS
  embed.py      CLIP image and text embeddings, crop padding
  store.py      FAISS IndexFlatIP over crops, metadata, persistence
  pipeline.py   indexing and search
  draw.py       OpenCV overlays and crop thumbnails
  api.py        FastAPI surface
scripts/
  fetch_images.py  fixed COCO val2017 ids, reproducible corpus
  export_onnx.py   ONNX export
  build_index.py   detect, crop, embed, index
  benchmark.py     parity then latency
```

## Why `IndexFlatIP`

Exact cosine search, no training step, and at 151 crops the brute-force scan is
microseconds. An approximate index would be a premature optimisation that also
makes results non-reproducible. Past roughly 100k vectors, `IndexIVFFlat` or HNSW
becomes the right call - not before.

## Known limits

- The detector still bounds what is findable. If YOLO proposes no region over an
  object, CLIP never sees it, so open vocabulary applies to *ranking*, not to
  *detection*. A truly open-vocabulary detector such as OWL-ViT or YOLO-World
  would close that gap, at a large cost in CPU latency.
- CLIP cosine values are not calibrated. 0.26 is a strong match for one query
  and mediocre for another, so there is no meaningful absolute cut-off - only a
  ranking. The UI shows the score rather than pretending a threshold exists.
- Segmentation masks are computed and overlaid but not indexed. Mask-aware
  pooling, embedding only the pixels inside the mask, would reduce background
  bleed in crowded scenes.
- Single process, in-memory index, rebuilt from scratch. No incremental delete.

## Licence

**AGPL-3.0**, because Ultralytics YOLO11 is AGPL-3.0 and this links against it.
Swapping the detector for an Apache-licensed one (RT-DETR, YOLOX) would allow a
permissive licence; the `Detection` interface in `detect.py` is the only thing a
replacement needs to satisfy.
