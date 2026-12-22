# Mineral-identification-Raman
**How minerals can be identified from their Raman spectrum.**

This repository contains two parts:
1. **Pre-processing** of measured Raman spectra.
2. **Identification** of minerals from Raman spectra.

## Contents
- [Author](#author)
- [Associated publications](#associated-publications)
- [Python version and packages](#python-version-and-packages)
- [How to cite](#how-to-cite)
- [Structure and running the code](#structure-and-running-the-code)
- [Third-party models and data](#third-party-models-and-data)

## Author
Dhiraj Gokuladas

## Associated publications
- **Pre-processing:** Gokuladas, Dhiraj, et al. "A Raman measurement and pre-processing method for the fast in situ identification of minerals." Minerals 15.12 (2025): 1316. https://doi.org/10.3390/min15121316
- **Identification:** A manuscript describing the identification method is currently under review. The full reference will be added here after publication.

## Python version and packages
Python 3.6.0, NumPy 1.19.5, pandas 0.25.3, SciPy 1.5.4, Matplotlib 3.3.4, TensorFlow 2.6.2, pybaselines 1.0.0

## How to cite
If you use any part of this repository — including source code, measurement data, scripts, or derived outputs — in academic publications, reports, technical documents, or other research, please cite:

1. Repository: **Gokuladas, D. (2026). Mineral-identification-Raman [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25330689**<br>
2. Pre-processing publication: **Gokuladas, Dhiraj, et al. "A Raman measurement and pre-processing method for the fast in situ identification of minerals." Minerals 15.12 (2025): 1316. https://doi.org/10.3390/min15121316**<br>
3. Identification publication: A manuscript is under review. Please cite it once it is published; the reference will be added here.

## Structure and running the code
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
├──Identification/<br>
│  ├──Data/<br>
│  │   ├──Measured/<br>
│  │   │   ├──Sample 1_1_Fingerprint region 1.txt<br>
│  │   │   ├──Sample 1_1_Fingerprint region 2.txt<br>
│  │   │   ├──Sample 1_1_Large Raman shift region.txt<br>
│  │   │   ├──Sample 1_2_Fingerprint region 1.txt<br>
│  │   │   ├──Sample 1_2_Fingerprint region 2.txt<br>
│  │   │   ├──Sample 1_2_Large Raman shift region.txt<br>
│  │   │   ├──Sample 2_Fingerprint region 1.txt<br>
│  │   │   ├──Sample 2_Fingerprint region 2.txt<br>
│  │   │   ├──Sample 2_Large Raman shift region.txt<br>
│  │   │   ├──Sample 3_Fingerprint region 1.txt<br>
│  │   │   ├──Sample 3_Fingerprint region 2.txt<br>
│  │   │   └──Sample 3_Large Raman shift region.txt<br>
│  │   └──RRUFF/<br>
│  │       └──README.txt<br>
│  ├──Database/<br>
│  │   └──Database.pkl<br>
│  ├──Model/<br>
│  │   └──pretrained_serds_backgroundrejection.h5<br>
│  ├──Function_pre_processing.py<br>
│  ├──Function_identification.py<br>
│  └──Main_identification.py<br>
├──LICENSE<br>
├──CITATION.cff<br>
└──README.md<br>

### Pre-processing
Clone the repository 'Mineral-identification-Raman', change the working directory to 'Pre-processing' in the IDE, and run the 'Main_pre_processing.py' file.

### Identification
Clone the repository 'Mineral-identification-Raman', change the working directory to 'Identification' in the IDE and run the 'Main_identification.py' file. The 'Function_pre_processing.py' file in this folder is the same as in the 'Pre-processing' folder, so the identification can be run without the Pre-processing folder.

### RRUFF spectra (Identification only)
The RRUFF spectra are used only in the Identification part, and are not included in this repository. To reproduce the corresponding results, download the following spectra from the RRUFF database (https://rruff.info) and place them in the folder 'Identification/Data/RRUFF':
- Gypsum: X050097
- Epsomite: X050074
- Anhydrite: R061102
- Polyhalite: R070209

The expected file names are given in 'Main_identification.py'.

## Third-party models and data
### U-Net model
This work incorporates the U-Net model 'pretrained_serds_backgroundrejection.h5' from:<br>
**Gebrekidan, M. T., Knipfer, C., & Braeuer, A. S. (2021). Refinement of spectra using a deep neural network: Fully automated removal of noise and background. Journal of Raman Spectroscopy, 52(3), 723-736. https://doi.org/10.1002/jrs.6053**<br>
Please cite this work as well if the model is used.

### RRUFF database (Identification only)
If you use the RRUFF spectra, please cite the RRUFF database:<br>
**Lafuente, B., Downs, R. T., Yang, H., & Stone, N. (2015). The power of databases: the RRUFF project. Highlights in Mineralogical Crystallography, T Armbruster and R M Danisi, Eds., Berlin, Germany, W. De Gruyter, 1–30.**