writeups/ is my description of the project
model_refs/ may include the technical report of the a given model used in our experiments, pulled only if convenient.

# WRITEUP CHANGES
"Different models have different pixel-per-token and number of layers. Depth can be normalized simply by $d=\ell/L$. For token size, we can resize every image in the dataset to a fixed size, determine a grid of image cells onto this fixed size, and report reconstruction performance per cell, not per token."
-> For the pixel-per-token, this is too much machinery, and still provides confounds with token overlap in different grids. Instead the reconstruction objective will always be for the image in either {224^2, 56^2}. Some models have fixed resolution which will provide different sized heatmaps, but many models in the matched pairs are either native resolution or similar patch size so this is a small confound and can be easily studied / explained.
