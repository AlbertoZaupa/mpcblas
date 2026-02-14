Before addressing what I am asking in this prompt, please have a careful read of README.md, which contains essential information about this project.

I recently added a "time_invariant" version for all riccati and lqr solver routines, found in src/ocp/riccati.c and src/ocp/lqr.c. 
In these versions we assume that matrices A and B are constant.
I would like you to update the timing utilities to accept a --ti parameter that can either be 0 or 1 and that determines whether we will use the time invariant version of the code or not.
You should also update test/ocp/test.py to test the new routines, which will probably involve changing the wrapper to also take a ti flag.

When you run the python script remember to use conda run -n osmpc python test/ocp/test.py, don't create new virtual environments.
