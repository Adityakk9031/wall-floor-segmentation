## 6. Failure cases

Picked from the lowest-scoring test photos and from a random sample.

![Failure cases: input, ground truth, prediction](https://raw.githubusercontent.com/Adityakk9031/wall-floor-segmentation/main/results/figures/failures.jpg)

1. **Painted murals.** The panels look like framed pictures, which are *other*. Only the wider context shows that they are painted on the wall.
2. **Patterned textile on a wall.** The model reads it as a curtain or blanket. The truth counts it as wall, which is debatable.
3. **Dark windows at night.** Dark glass, dark wood and shadow have almost no contrast, so the wall mask spills over the windows.
4. **Close-up without a room.** The surface under the microwave is a worktop, but "horizontal surface at the bottom of the frame" is what floors usually look like.
5. **Mirrors.** The reflection really does show a wall. Nothing in the network models reflections.
6. **Label errors.** Here the truth marks the *floor* as wall, and the prediction is mostly right. So some low scores come from the labels, not the model.
