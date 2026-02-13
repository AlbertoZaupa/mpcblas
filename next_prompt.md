Before addressing what I am asking in this prompt, please have a careful read of README.md, which contains essential information about this project.

I am observing a massing drop in performance for riccati solution routine "riccati_solve" (at src/ocp/riccati.c), on avx2 (the platform you are on). Running the timing utility "time_riccati" with default parameters (what you should use), I see an average time north of 1700 us, which is about a 4x slowdown from the ~480 that I was observing until recently.
I guess some recent change should be the culprit, but I couldn't pinpoint the actual reason. For example, timining fma_mm, cholesky, trsm, syrk and spdinv with their respective timining utilities I am not observing anything unusual.

Your task is to identify the reason for this regression, and to address the issue.