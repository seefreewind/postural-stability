# Limits of stability inference from postural sway under unknown coloured disturbances

Yu Zhang, Yi Zha, Da Lin and Jinfei Zhuang

This repository contains numerical examples, simulations and analyses of two public balance datasets. The question is whether a change in stability can be inferred from sway when the disturbance spectrum is unknown. The empirical analyses evaluate prediction and model compatibility. They do not provide ground-truth stability labels.

## Reproduce the analyses

Use a clean checkout on macOS or Linux with Python 3.12, Bash and curl. Run the commands from the repository root with the virtual environment active. Keep Python assertions enabled.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh simulation
python verify.py --simulation
~~~

This first stage needs no human data. It builds the root library and runs calibration, 13 simulation scenarios with 1,000 replicates per scenario, prescribed-root examples, numerical enclosures and finite-band calculations. Compare V3/results/formal_sim.csv and formal_epsilon.csv with the same files in reference/. The equal-spectrum control uses the common geometric-mean spectrum.

### Empirical replay

Review both source repositories and their terms before downloading. The download uses several GB and creates local participant-level files. Keep raw/, results/, V3/results/, logs/ and generated figures private.

* H — [Human Balance Evaluation Database 1.0.0](https://physionet.org/content/hbedb/1.0.0/), [dataset article](https://doi.org/10.7717/peerj.2648).
* P — [Posture Data Set v1](https://doi.org/10.6084/m9.figshare.4525082.v1), [dataset article](https://doi.org/10.7717/peerj.3626).

After simulation, run the following in order. Skip the download if a verified raw/ directory with the same layout is already present.

~~~bash
bash scripts/sources.sh
bash run.sh empirical
python verify.py
bash run.sh figures
~~~

The download reads the versioned Figshare file list and retrieves force and marker records. Inspect logs/pds.log if a download fails. The empirical stage verifies inputs, computes predictions from three conditions, writes a local prediction lock, then evaluates the held-out eyes-closed foam condition. Use a fresh checkout for each new replay. The last command writes plots under V5/graphics/figures/.

## Reading the files

* scripts/ holds source acquisition, signal processing, grid construction, prediction, evaluation and kinematics. C00, C10, C01 and C11 encode eyes closed and foam surface as the first and second bits.
* V3/scripts/ holds the corrected simulations, numerical constructions, model refinements, sensitivity analyses and marker duplication audit. Duplicate marker pairs are identified through the source checksums. Six marker records are excluded from the cleaned motion analysis. The pressure analysis is unchanged.
* reference/ contains numerical benchmarks and aggregate CSV tables. roots, tangent, double, enclosure, opposite, search and finite* describe numerical calculations. formal_* and refinement summarize calibration, simulations or grid sensitivity. Hevaluation and Pevaluation report prediction metrics separately for H and P. The main multitaper rows include 158 and 49 evaluable participants, respectively. contrasts and carry summarize comparisons. motion_compare includes the original motion comparison. Use motion_audit for the sensitivity analysis with 43 complete participants after exclusion.
* V5/numeric/check.py checks reported values at their displayed precision and writes V5/numeric/checks.csv. Compare against reference/checks.csv. Differences in floating-point libraries and optimization can affect the last digits. The public checks omit an individual-level diagnostic.
* reference/prediction.lock and sim.lock are historical hash manifests. They refer to the original study files, including internal planning files and the earlier simulation code. The public replay creates a separate lock using the corrected simulations and distributed files. Neither a replay nor a local timestamp establishes independent preregistration.

## Citation and reuse

Cite the software by author, title and release version, and cite the original data sources separately. The code is distributed under the [MIT License](LICENSE). The authors’ simulation and aggregate tables in reference/ are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute Yu Zhang, Yi Zha, Da Lin and Jinfei Zhuang, link to this repository and indicate changes. Original datasets remain subject to their respective source terms.
