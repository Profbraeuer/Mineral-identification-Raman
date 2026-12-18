# Mineral-identification-Raman
**How minerals can be identified from their Raman spectrum.**

## Pre-processing
### Author 
Dhiraj Gokuladas

### Associated publication
**Gokuladas, Dhiraj, et al. "A Raman measurement and pre-processing method for the fast in situ identification of minerals." Minerals 15.12 (2025): 1316. https://doi.org/10.3390/min15121316**

### Python version
3.6 or 3.9

### How to cite
If you use any part of this repository — including source code, measurement data, scripts, or derived outputs — in academic publications, reports, technical documents, or other research, please cite:

1.Repository: **Gokuladas, D. (2026). Mineral-identification-Raman [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25330689**<br>
2.Publication: **Gokuladas, Dhiraj, et al. "A Raman measurement and pre-processing method for the fast in situ identification of minerals." Minerals 15.12 (2025): 1316. https://doi.org/10.3390/min15121316**

### Structure and running the code
Mineral-identification-Raman/<br>
├──Pre-processing/<br>
│  ├──Data/<br>
│  │   ├──Anhydrite sample 1_Fingerprint region 1.csv<br>
│  │   ├──Anhydrite sample 1_Fingerprint region 2.csv<br>
│  │   ├──Anhydrite sample 1_Large Raman shift region.csv<br>
│  │   ├──Anhydrite sample 2_Fingerprint region 1.csv<br>
│  │   ├──Anhydrite sample 2_Fingerprint region 2.csv<br>
│  │   ├──Anhydrite sample 2_Large Raman shift region.csv<br>
│  │   ├──Anhydrite sample_Fingerprint region 1.csv<br>
│  │   ├──Gypsum sample_Fingerprint region 2.csv<br>
│  │   └──Gypsum sample_Large Raman shift region.csv<br>
│  ├──Model/<br>
│  │   └──pretrained_serds_backgroundrejection.h5<br>
│  ├──Function_pre_processing.py<br>
│  └──Main_pre_processing.py<br>
└──README.md<br>

By cloning the repository 'Mineral-identification-Raman' and then changing the working directory to 'Pre-processing' in the IDE, run the 'Main_pre_processing.py' file.

### Third-Party Models:
This work incorporates the U-Net model 'pretrained_serds_backgroundrejection.h5' from:<br>
**Gebrekidan, M. T., Knipfer, C., & Braeuer, A. S. (2021). Refinement of spectra using a deep neural network: Fully automated removal of noise and background. Journal of Raman Spectroscopy, 52(3), 723-736.  https://doi.org/10.1002/jrs.6053**<br>
Please cite this work as well if the model is used.
