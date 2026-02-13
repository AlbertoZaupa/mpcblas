Before addressing what I am asking in this prompt, please have a careful read of README.md, which contains essential information about this project.

I recently added a new routine for solving lqr problems, "solvelqr_hybrid" which is to be coupled with the riccati solver "riccati_solve_hybrid", in the same way that "solvelqr_inv" is to be coupled with "riccati_solve_inv".
These routines can be found in src/ocp/riccati.c and src/ocp/lqr.c.
I would like you to update the python utility test/ocp/test.py that is used for checking correctness of the various routines. Note that the identifiers for the riccati routines where changed recently, now ID 1 is reserved for "riccati_solve_hybrid" instead of "riccati_solve_chol". 

To run the python script, use the conda environment osmpc through "conda run -n osmpc python test/ocp/test.py". Don't create a new virtual environment.