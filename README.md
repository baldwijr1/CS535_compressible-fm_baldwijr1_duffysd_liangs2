# Fluid Simulation on Compressible Flow Maps

[**Duowen Chen** ](https://cdwj.github.io/)**\***, [**Zhiqi Li** ](https://zhiqili-cg.github.io/)**\***, [Taiyuan Zhang](https://orcid.org/0000-0002-7395-5372), [Jinjin He](https://jinjinhe2001.github.io/), [Junwei Zhou](https://zjw49246.github.io/website/), [Bart G van Bloemen Waanders](https://www.bing.com/ck/a?!&&p=b8db80e3bfb8d21a5eee6a33a29bf04ee4fcbf5dcc0c7ed16cb8c87826e9121dJmltdHM9MTc2MjkwNTYwMA&ptn=3&ver=2&hsh=4&fclid=3940d475-7898-6d61-0063-c11979016c79&psq=Bart+G+van+Bloemen+Waanders&u=a1aHR0cHM6Ly93d3cuc2FuZGlhLmdvdi9jY3Ivc3RhZmYvYmFydC1nLXZhbi1ibG9lbWVuLXdhYW5kZXJzLw), [Bo Zhu](https://www.cs.dartmouth.edu/~bozhu/)

*Joint First Author

**About this fork:** This is a fork created for a CS 535 class project at SUNY Polytechnic  
Project group: Simon Liang, Stephen Duffy, Josh Baldwin

## Modifications
Focusing on the comparable flow component.  

Attempted to improve render performance through optimization of compute kernels. This took the form of combing related kernels to reduce the number of kernel dispatches necessary.  

Additional experiment: attempted to get this project running under different compute backends (ie: not CUDA). The primary obstacle was gpu transfer limits. To overcome this limitation, the work was sliced into separate dispatches. unfortunately, we eventually encountered a driver crash that completely halted development of this experiment.

[![webpage](https://img.shields.io/badge/Project-Homepage-green)](https://cdwj.github.io/projects/compressible-flowmap-project-page/index.html)
[![paper](https://img.shields.io/badge/Paper-Preprint-red)](https://cdwj.github.io/projects/compressible-flowmap-project-page/static/pdfs/SIG_2025__Compressible_Flow_Map_Upload.pdf)
[![code](https://img.shields.io/badge/Source_Code-Github-blue)](https://github.com/CDWJ/compressible-fm)

This repo stores the source code of our SIGGRAPH 2025 paper **Fluid Simulation on Compressible Flow Maps**

<figure>
  <img src="./teaser.png" align="left" width="100%" style="margin: 0% 5% 2.5% 0%">
  <figcaption> We present diverse phenomena simulated using our compressible flow map method. From small-scale water striders swimming on the surface of a
pond, to large-scale ships on vast oceans, and a Dragon capsule landing on Mars, our simulator captures both compressible and weakly compressible dynamics
spanning various scales of applications with a single unified framework.</figcaption>
</figure>
<br />

## Abstract

This paper presents a unified compressible flow map framework designed to accommodate diverse compressible flow systems, including high-Mach-number flows (e.g., shock waves and supersonic aircraft), weakly compressible systems (e.g., smoke plumes and ink diffusion), and incompressible systems evolving through compressible acoustic quantities (e.g., free-surface shallow water). At the core of our approach is a theoretical foundation for compressible flow maps based on Lagrangian path integrals, a novel advection scheme for the conservative transport of density and energy, and a unified numerical framework for solving compressible flows with varying pressure treatments. We validate our method across three representative compressible flow systems, characterized by varying fluid morphologies, governing equations, and compressibility levels, demonstrating its ability to preserve and evolve spatiotemporal features such as vortical structures and wave interactions governed by different flow physics. Our results highlight a wide range of novel phenomena, from ink torus breakup to delta wing tail vortices and vortex shedding on free surfaces, significantly expanding the range of fluid systems that flow-map methods can handle.

## Modifications in This Fork

For our new experiments, we focused on the **compressible flow** component, as it was arguably the most important contribution of the original research.

### Which script do I run?

| Experiment | Script | Description |
|---|---|---|
| Original experiments | `orig_run.py` | The unmodified simulation from the original authors, kept as a baseline. |
| New experiments | `new_run.py` | Our modified version (for our experiments). |


### Setup

This project can be implemented in a conda or regular python environment (conda used for steps below).
To create environment and install needed packages, run the following:

```bash
conda create -n compress python=3.10 -y
conda activate compress
python -m pip install --upgrade pip
```
Use pip to install the following:
```
python -m pip install `
  "einops>=0.4.1" `
  "kornia>=0.6.5" `
  "pytorch-lightning>=1.7.7" `
  "matplotlib>=3.5.2" `
  "opencv-python>=4.6.0.66" `
  imageio `
  imageio-ffmpeg `
  scipy `
  tensorboard `
  vtk `
  "taichi==1.6.0"

python -m pip install libigl
python -m pip install open3d
```

Compressible flow:
```bash
cd compressible
python preprocess_mesh.py
# For original results:
python orig_run.py
# For new results:
python new_run.py
```

`preprocess_mesh.py` likely will only need to be run once before the first simulation. However, if you get an error such as the one shown below, run it again:
```
FileNotFoundError: [Errno 2] No such file or directory: './boundary_mask_plane.npy'
```

### Other Scenes (original code, not modified in this fork or used in final implementation)
* Note that these have additional dependencies and may require additonal file changes to run. Since we did not use them
* in experiments 1 or 2, we did not reconfigure the code to run them.
  
Shallow water:
```bash
cd swe
python run.py
```

Weakly compressible flow:
```bash
cd weakly_compressible
python run.py
```
