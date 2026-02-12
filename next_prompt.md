Before addressing what I am asking in this prompt, please have a careful read of README.md, which contains essential information about this project.

I added some code in the src/ocp folder for solving Ricatti recursions, as well as the needed definitions in include/ocp. 
I would like you to create a utility whose source will be test/ocp/time_riccati.cpp, which allows to time the riccati recursion for different values of N, n, m (note that given the fact that we are relying on TH=16 linear algebra, we need to require n and m to be multiples of 16). Differently from most other utilities in the test folder, this one will not check correctness.
Note that you will need to instantiate matrices A[k], B[k], Q[k], R[k]. You can just set Q and R to the identity of appropriate size, while you should choose time invariant A and B, while making sure that A is stable for better numerical stability.

Default values of N, n and m will be N = 30, n = 64, m = 32, nreps will be equal to 2^12.