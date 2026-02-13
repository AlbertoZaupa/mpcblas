Before addressing what I am asking in this prompt, please have a careful read of README.md, which contains essential information about this project.

In test/ocp you find a testing utility for the riccati and lqr solver routines that are in src/ocp. It appears that currently the correctness checks are not passing, and I would like you to address the root cause. 

Note that the test relies on a python wrapper that can be built with the setup.py at the root of the project. Also, when you run the python script you will want to use the conda environment "osmpc".