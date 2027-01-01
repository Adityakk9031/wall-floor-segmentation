## 6. Failure cases

Picked from low-scoring test photos and from a random sample.

![Failure cases: input, ground truth, prediction](https://raw.githubusercontent.com/Adityakk9031/wall-floor-segmentation/main/results/figures/failures.jpg)

1. **Sloping attic walls.** A surface that leans over the room could be a wall or a ceiling. The model leaves most of it out, probably because sloping walls are rare in the training photos.
2. **Painted murals.** The panels look like framed pictures, which are *other*. Only the wider context shows that they are painted on the wall.
3. **Dark rooms.** Dark glass, dark wood and shadow have almost no contrast, so the outlines around the windows are loose.
4. **Close-up without a room.** The surface under the microwave is a worktop, but "horizontal surface at the bottom of the frame" is what floors usually look like.
5. **Lowered ceiling.** The band above the mirrors has a vertical front edge and the same colour as a wall.
6. **Label errors.** Here the truth marks the *floor* as wall, and the prediction is mostly right. So some low scores come from the labels, not the model.

**Thin parts** such as chair legs and lamp cords are another weak spot: the model often cuts out only part of them.
