# Notes on the conv2d and linear work

Results, lessons and small tables that belong to the code on `refs/sync/dev`. This line has a history of its own and holds no code of ExecuTorch.

| File | What |
|---|---|
| `how-we-work.md` | the lines on the fork, how to sync them, how a pull request for upstream is made |
| `conv2d/780m/results.md` | how fast the conv2d kernels are on the Radeon 780M |
| `conv2d/780m/lessons.md` | what we learned about writing kernels, about measuring, and about this GPU and its driver |
| `conv2d/780m/one-pixel-pictures.md` | 1x1 layers on a 1x1 picture: which gather form to take |
| `conv2d/780m/tables/` | the same results as small CSV files |
| `linear/780m-one-row.md` | the fully connected layer with one input row |

Some notes stay beside the code on `refs/sync/dev`: `sarc/conv2d-wmma/NEW-KERNELS.md` (the kernels of 24 December and how to switch them on) and the records in `sarc/conv2d-wmma/m51/`. Those in `m51/` stay there until the company side has decided where they belong.

## What may be written here

This line does not show up in the list of branches, but anyone who knows its name can read it.

- **Yes:** conclusions, ratios, small tables about layers of public networks, small scripts.
- **No:** raw logs, binary files, anything that is not released, anything internal (networks, machines, people, absolute times of internal devices), documents of other companies.
- Every number comes with the GPU, the driver version and the date. A number that turned out to be wrong is corrected in place, with one line that says so.
