## 7. Discussion

**Strengths.** Works across room types, lighting and framing. Separates walls from similar-coloured ceilings, doors and wardrobes. Trains in under an hour on a laptop, because the backbone is frozen.

**Limitations.** Needs a roughly upright photo of a room. Thin objects (chair legs, lamp stands) are often swallowed, because the output is a quarter of the input resolution. Mirrors, murals and close-ups confuse it. Always answers, even for photos that are not interiors.

**Alternatives considered**

| Option | Why not |
|---|---|
| Pre-trained segmentation models (SAM, SegFormer, Mask2Former) | Not allowed by the brief |
| Room-layout estimation (vanishing points, box-shaped room) | Finds the wall/floor line but not the furniture in front of it, and fails in rooms that are not box-shaped |
| Depth estimation plus plane fitting | Principled, but needs a second large model, and cannot tell a table top from a floor or a wardrobe from a wall |
| Fine-tuning the whole backbone | Likely more accurate, but slower to train and further from the spirit of the constraints |

**To make it more robust for real use**

1. Collect and label a few hundred real phone photos, focused on mirrors, glossy floors, empty rooms and night shots.
2. Add training examples with rotation, darkness and blur.
3. Use depth or surface direction as an extra training signal, so that the model learns horizontal versus vertical explicitly.
4. Return a confidence value, and warn when the photo is upside down or not an interior.
5. Distil into a small convolutional network for phones.
