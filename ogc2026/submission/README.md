# submission

This folder is for developing a new algorithm from scratch. It is not a refactored, copied, or wrapped version of the `baseline/` code.

## File Roles

- `myalgorithm.py`: Official entry point for Algorithm Tester. It keeps the required `algorithm(prob_info, timelimit)` interface and will later manage runtime, initial construction, feasibility checks, improvement, and final conversion to official operations.
- `parameters.py`: Minimal configuration placeholder for future experiments such as block ordering, candidate generation, time-budget splits, iteration limits, random seed, and objective-related options.
- `initial_solution.py`: Skeleton for future initial-solution construction, including block ordering, candidate generation, placement choice, and full assignment assembly.
- `collision.py`: Convenience wrappers around the official feasibility utilities so the algorithm can call `Bay`, `Block`, `check_collisions`, `check_entry`, `check_exit`, and `check_feasibility` more easily.
- `utils.py`: Official checking file copied into this folder. Do not modify it.

## Important Rules

- Select the `submission/` folder in Algorithm Tester when you want to run this new algorithm scaffold.
- Keep the public interface `algorithm(prob_info, timelimit)` unchanged.
- `utils.py` must remain identical to the official checker. Do not edit it.
- The current state is only a scaffold. Detailed algorithm logic has intentionally been left as TODO / NotImplementedError for later implementation.
