#Author: Dhiraj Gokuladas
#Related publication: Gokuladas, D., Sohr, J., Braeuer, A. S., & Freyer, D. (2025). A Raman measurement and pre-processing method for the fast in situ identification of minerals. Minerals, 15(12), 1316.
#Python version: 3.6 or 3.9
import numpy as np
import pandas as pd
import tensorflow as tf
import os
import matplotlib.pyplot as plt
from Function_pre_processing import *



current_working_directory=os.getcwd()
data_folder_name='Data'
model_folder_name='Model'

mineral_names=np.array(['Gypsum', 'Anhydrite sample 1', 'Anhydrite sample 2'])
mineral_name=Window(mineral_names)
if mineral_name=='Gypsum':
    #Gypsum
    file_path_fingerprint_1=os.path.join(current_working_directory,data_folder_name,'Gypsum sample_Fingerprint region 1.csv')
    file_path_fingerprint_2=os.path.join(current_working_directory,data_folder_name,'Gypsum sample_Fingerprint region 2.csv')
    file_path_large_ramanshift=os.path.join(current_working_directory,data_folder_name,'Gypsum sample_Large Raman shift region.csv')
    cutting_wavelength=808#Start wavelength for the Raman spectrum
    excitation_wavelength_785_1=783.9#Excitation wavelength corresponding to first NIR SERDS laser
    excitation_wavelength_671=671#Excitation wavelength corresponding to red laser
    need_0_1_normalization_predicted_fingerprint = False#If a normalization between 0-1 is needed or not for the pre-processed fingerprint region Raman spectrum
    need_0_1_normalization_predicted_large_ramanshift = False#If a normalization between 0-1 is needed or not for the pre-processed large Raman shift region spectrum
    exist_peaks_fingerprint = True#If Raman peaks are existing or not in the fingerprint region of the raw Raman spectrum
    exist_peaks_large_Raman_shift =True#If Raman peaks are existing or not in the large Raman shift region of the raw Raman spectrum
    correction_param={
                    'exist_fluorescence_fingerprint':False,#If narrow fluorescence bands are existing or not in fingerprint region.
                    'exist_fluorescence_large_raman_shift':False,#If narrow fluorescence bands are existing or not in large Raman shift region.
                    'correction_needed_predicted_fingerprint':False,#If fluorescence bands are existing and needs to be removed or not, if not completly removed in the pre-processed fingerprint region Raman spectrum
                    'correction_start_wavelength':0,#Start wavelength of narrow fluorescence band region, put 0 if no fluorescence exist
                    'correction_end_wavelength':0#End wavelength of narrow fluorescence band region, put 0 if no fluorescence exist
                    }
elif mineral_name=='Anhydrite sample 1':
    #Anhydrite sample 1
    file_path_fingerprint_1=os.path.join(current_working_directory,data_folder_name,'Anhydrite sample 1_Fingerprint region 1.csv')
    file_path_fingerprint_2=os.path.join(current_working_directory,data_folder_name,'Anhydrite sample 1_Fingerprint region 2.csv')
    file_path_large_ramanshift=os.path.join(current_working_directory,data_folder_name,'Anhydrite sample 1_Large Raman shift region.csv')
    cutting_wavelength=808
    excitation_wavelength_785_1=783.9
    excitation_wavelength_671=671
    need_0_1_normalization_predicted_fingerprint = False
    need_0_1_normalization_predicted_large_ramanshift = False
    exist_peaks_fingerprint = True
    exist_peaks_large_Raman_shift =False
    correction_param={
                    'exist_fluorescence_fingerprint':True,
                    'exist_fluorescence_large_raman_shift':True,
                    'correction_needed_predicted_fingerprint':False,#Set to False to see the results before correction, change to True if needed
                    'correction_start_wavelength':863,
                    'correction_end_wavelength':920
                    }
elif mineral_name=='Anhydrite sample 2':   
    #Anhydrite sample 2
    file_path_fingerprint_1=os.path.join(current_working_directory,data_folder_name,'Anhydrite sample 2_Fingerprint region 1.csv')
    file_path_fingerprint_2=os.path.join(current_working_directory,data_folder_name,'Anhydrite sample 2_Fingerprint region 2.csv')
    file_path_large_ramanshift=os.path.join(current_working_directory,data_folder_name,'Anhydrite sample 2_Large Raman shift region.csv')
    cutting_wavelength=808
    excitation_wavelength_785_1=783.9
    excitation_wavelength_671=671
    need_0_1_normalization_predicted_fingerprint = False
    need_0_1_normalization_predicted_large_ramanshift = False
    exist_peaks_fingerprint = True
    exist_peaks_large_Raman_shift =False
    correction_param={
                    'exist_fluorescence_fingerprint':False,
                    'exist_fluorescence_large_raman_shift':False,
                    'correction_needed_predicted_fingerprint':False,
                    'correction_start_wavelength':0,
                    'correction_end_wavelength':0
                    }

else:
    raise ValueError('The mineral data corresponding to '+str(mineral_name)+' is not available!')



df_fingerprint_1=pd.read_csv(file_path_fingerprint_1, sep=',', decimal='.')
df_fingerprint_2=pd.read_csv(file_path_fingerprint_2, sep=',', decimal='.')
df_large_ramanshift=pd.read_csv(file_path_large_ramanshift, sep=',', decimal='.')


intensity_785_1 = np.array(df_fingerprint_1.iloc[0:,1])
intensity_785_2 = np.array(df_fingerprint_2.iloc[0:,1])
intensity_671 = np.array(df_large_ramanshift.iloc[0:,1])
wavelength = np.array(df_fingerprint_1.iloc[0:,0])




fig,ax=plt.subplots()
ax.plot(wavelength,intensity_785_1,linewidth = 2,label='$\mathregular{λ_{Ex.}}$ (783.9 nm)')
ax.plot(wavelength,intensity_785_2,linewidth = 2,label='$\mathregular{λ_{Ex.}}$ (784.5 nm)')
ax.plot(wavelength,intensity_671,linewidth = 2,label='$\mathregular{λ_{Ex.}}$ (671 nm)')
ax.set_xlabel('Wavelength/nm',fontsize=24)
ax.set_ylabel('Intensity/Counts',fontsize=24)
ax.set_title('Raw spectra',fontsize=24)
plt.xticks(fontsize=24)
plt.yticks(fontsize=24)
ax.legend(fontsize=24)
plt.show()



file_path_model=os.path.join(current_working_directory,model_folder_name,'pretrained_serds_backgroundrejection.h5')
model=tf.keras.models.load_model(file_path_model,compile=False)

predicted_intensity_785,ramanshift_785=FingerprintProcessing(intensity_785_1,intensity_785_2,wavelength,cutting_wavelength,excitation_wavelength_785_1,model,correction_param,need_0_1_normalization_predicted_fingerprint,exist_peaks_fingerprint)

predicted_intensity_671,ramanshift_671=LargeRamanshiftProcessing(intensity_671,wavelength,correction_param,cutting_wavelength,excitation_wavelength_671,model,need_0_1_normalization_predicted_large_ramanshift,exist_peaks_large_Raman_shift)

fig,ax=plt.subplots()
ax.plot(ramanshift_785,predicted_intensity_785,label='Processed fingerprint region')
ax.plot(ramanshift_671,predicted_intensity_671,label='Processed large Raman shift region')
ax.set_xlabel('Raman shift/cm⁻¹',fontsize=24)
ax.set_ylabel('Intensity/Arb. Units',fontsize=24)
ax.set_title('Processed spectra',fontsize=24)
plt.xticks(fontsize=24)
plt.yticks(fontsize=24)
ax.legend(fontsize=24)
plt.show()

