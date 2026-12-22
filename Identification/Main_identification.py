#Author: Dhiraj Gokuladas
#Related publication: A manuscript describing the identification method is currently under review. The full reference will be added here after publication.
#Python version: 3.6

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy as sp
import os
import tensorflow as tf
from Function_identification import *
from Function_pre_processing import *
current_working_directory=os.getcwd()
different_equipment_data_folder_name=os.path.join('Data','RRUFF')
same_equipment_data_folder_name=os.path.join('Data','Measured')
model_folder_name='Model'
database_folder_name='Database'



mineral_names=np.array(['Gypsum_X050097','Epsomite_X050074','Anhydrite_R061102','Polyhalite_R070209','Sample 1_1','Sample 1_2','Sample 2','Sample 3'])
mineral_name=Window(mineral_names)

if mineral_name=='Gypsum_X050097':
    file = os.path.join(current_working_directory,different_equipment_data_folder_name,'Gypsum__X050097__Raman__785______Raman_Data_Processed__f1c5d9717e55b7dfd56529bfaa7d.txt')
    deciding_fraction_785=0.1
    deciding_fraction_671=0.3
    width_ratio_pure_not_out_or_in_785=0.15
    width_ratio_pure_out_785=0.3
    width_ratio_pure_in_785=0.8
    large_peak_importance_785=0.5
    width_ratio_pure_not_out_or_in_671=0.15
    width_ratio_pure_out_671=0.3
    width_ratio_pure_in_671=0.8
    large_peak_importance_671=0.5
    shift_value_position=1
    adjust_value_FWHM=0
    large_ramanshift_norm=False
    data_type='different_equipment'

elif mineral_name=='Epsomite_X050074':
    file = os.path.join(current_working_directory,different_equipment_data_folder_name,'Epsomite__X050074__Raman__785______Raman_Data_Processed__51b4672a5891d76aace6580038fc.txt')
    deciding_fraction_785=0.1
    deciding_fraction_671=0.3
    width_ratio_pure_not_out_or_in_785=0.15
    width_ratio_pure_out_785=0.3
    width_ratio_pure_in_785=0.8
    large_peak_importance_785=0.5
    width_ratio_pure_not_out_or_in_671=0.15
    width_ratio_pure_out_671=0.3
    width_ratio_pure_in_671=0.8
    large_peak_importance_671=0.5
    shift_value_position=1
    adjust_value_FWHM=0
    large_ramanshift_norm=False
    data_type='different_equipment'

elif mineral_name=='Anhydrite_R061102':
    file = os.path.join(current_working_directory,different_equipment_data_folder_name,'Anhydrite__R061102__Raman__785______Raman_Data_Processed__23b7897b20ccbe955da31ffc36f6.txt')
    deciding_fraction_785=0.1
    deciding_fraction_671=0.3
    width_ratio_pure_not_out_or_in_785=0.15
    width_ratio_pure_out_785=0.3
    width_ratio_pure_in_785=0.8
    large_peak_importance_785=0.5
    width_ratio_pure_not_out_or_in_671=0.15
    width_ratio_pure_out_671=0.3
    width_ratio_pure_in_671=0.8
    large_peak_importance_671=0.5
    shift_value_position=2
    adjust_value_FWHM=0
    large_ramanshift_norm=False
    data_type='different_equipment'

elif mineral_name=='Polyhalite_R070209':
    file = os.path.join(current_working_directory,different_equipment_data_folder_name,'Polyhalite__R070209__Raman__785______Raman_Data_Processed__de9e8111bd52fa917739901f086d.txt')
    deciding_fraction_785=0.1
    deciding_fraction_671=0.3
    width_ratio_pure_not_out_or_in_785=0.15
    width_ratio_pure_out_785=0.3
    width_ratio_pure_in_785=0.8
    large_peak_importance_785=0.5
    width_ratio_pure_not_out_or_in_671=0.15
    width_ratio_pure_out_671=0.3
    width_ratio_pure_in_671=0.8
    large_peak_importance_671=0.5
    shift_value_position=2
    adjust_value_FWHM=0
    large_ramanshift_norm=False
    data_type='different_equipment'

elif mineral_name=='Sample 1_1':
    file_path_fingerprint_1=os.path.join(current_working_directory,same_equipment_data_folder_name,'Sample 1_1_Fingerprint region 1.txt')
    file_path_fingerprint_2=os.path.join(current_working_directory,same_equipment_data_folder_name,'Sample 1_1_Fingerprint region 2.txt')
    file_path_large_ramanshift=os.path.join(current_working_directory,same_equipment_data_folder_name,'Sample 1_1_Large Raman shift region.txt')
    cutting_wavelength=808
    excitation_wavelength_785_1=783.9
    excitation_wavelength_671=671
    need_normalization_predicted_fingerprint = True
    need_normalization_predicted_large_ramanshift = True
    exist_peaks_fingerprint=True
    exist_peaks_large_Raman_shift =True
    correction_param={
                    'exist_fluorescence_fingerprint':False,
                    'exist_fluorescence_large_raman_shift':False,
                    'correction_needed_predicted_fingerprint':False,
                    'correction_start_wavelength':0,
                    'correction_end_wavelength':0
                    }   
    deciding_fraction_785=0.1
    deciding_fraction_671=0.3
    width_ratio_pure_not_out_or_in_785=0.15
    width_ratio_pure_out_785=0.3
    width_ratio_pure_in_785=0.8
    large_peak_importance_785=0.5
    width_ratio_pure_not_out_or_in_671=0.15
    width_ratio_pure_out_671=0.3
    width_ratio_pure_in_671=0.8
    large_peak_importance_671=0.5
    shift_value_position=0
    adjust_value_FWHM=0
    data_type='same_equipment'
    
elif mineral_name=='Sample 1_2':
    file_path_fingerprint_1=os.path.join(current_working_directory,same_equipment_data_folder_name,'Sample 1_2_Fingerprint region 1.txt')
    file_path_fingerprint_2=os.path.join(current_working_directory,same_equipment_data_folder_name,'Sample 1_2_Fingerprint region 2.txt')
    file_path_large_ramanshift=os.path.join(current_working_directory,same_equipment_data_folder_name,'Sample 1_2_Large Raman shift region.txt')
    cutting_wavelength=808
    excitation_wavelength_785_1=783.9
    excitation_wavelength_671=671
    need_normalization_predicted_fingerprint = True
    need_normalization_predicted_large_ramanshift = True
    exist_peaks_fingerprint=True
    exist_peaks_large_Raman_shift =True
    correction_param={
                    'exist_fluorescence_fingerprint':False,
                    'exist_fluorescence_large_raman_shift':False,
                    'correction_needed_predicted_fingerprint':False,
                    'correction_start_wavelength':0,
                    'correction_end_wavelength':0
                    }  
    deciding_fraction_785=0.1
    deciding_fraction_671=0.3
    width_ratio_pure_not_out_or_in_785=0.15
    width_ratio_pure_out_785=0.3
    width_ratio_pure_in_785=0.8
    large_peak_importance_785=0.5
    width_ratio_pure_not_out_or_in_671=0.15
    width_ratio_pure_out_671=0.3
    width_ratio_pure_in_671=0.8
    large_peak_importance_671=0.5
    shift_value_position=0
    adjust_value_FWHM=0
    data_type='same_equipment'
    
elif mineral_name=='Sample 2':
    file_path_fingerprint_1=os.path.join(current_working_directory,same_equipment_data_folder_name,'Sample 2_Fingerprint region 1.txt')
    file_path_fingerprint_2=os.path.join(current_working_directory,same_equipment_data_folder_name,'Sample 2_Fingerprint region 2.txt')
    file_path_large_ramanshift=os.path.join(current_working_directory,same_equipment_data_folder_name,'Sample 2_Large Raman shift region.txt')
    cutting_wavelength=808
    excitation_wavelength_785_1=783.9
    excitation_wavelength_671=671
    need_normalization_predicted_fingerprint = True
    need_normalization_predicted_large_ramanshift = False
    exist_peaks_fingerprint=True
    exist_peaks_large_Raman_shift =False
    correction_param={
                    'exist_fluorescence_fingerprint':False,
                    'exist_fluorescence_large_raman_shift':False,
                    'correction_needed_predicted_fingerprint':False,
                    'correction_start_wavelength':0,
                    'correction_end_wavelength':0
                    }   
    deciding_fraction_785=0.1
    deciding_fraction_671=0.3
    width_ratio_pure_not_out_or_in_785=0.15
    width_ratio_pure_out_785=0.3
    width_ratio_pure_in_785=0.8
    large_peak_importance_785=0.5
    width_ratio_pure_not_out_or_in_671=0.15
    width_ratio_pure_out_671=0.3
    width_ratio_pure_in_671=0.8
    large_peak_importance_671=0.5
    shift_value_position=0
    adjust_value_FWHM=0
    data_type='same_equipment'

elif mineral_name=='Sample 3':
    file_path_fingerprint_1=os.path.join(current_working_directory,same_equipment_data_folder_name,'Sample 3_Fingerprint region 1.txt')
    file_path_fingerprint_2=os.path.join(current_working_directory,same_equipment_data_folder_name,'Sample 3_Fingerprint region 2.txt')
    file_path_large_ramanshift=os.path.join(current_working_directory,same_equipment_data_folder_name,'Sample 3_Large Raman shift region.txt')
    cutting_wavelength=808
    excitation_wavelength_785_1=783.9
    excitation_wavelength_671=671
    need_normalization_predicted_fingerprint = True
    need_normalization_predicted_large_ramanshift = True
    exist_peaks_fingerprint=True
    exist_peaks_large_Raman_shift =True
    correction_param={
                    'exist_fluorescence_fingerprint':False,
                    'exist_fluorescence_large_raman_shift':False,
                    'correction_needed_predicted_fingerprint':False,
                    'correction_start_wavelength':0,
                    'correction_end_wavelength':0
                    }  
    deciding_fraction_785=0.1
    deciding_fraction_671=0.3
    width_ratio_pure_not_out_or_in_785=0.15
    width_ratio_pure_out_785=0.3
    width_ratio_pure_in_785=0.8
    large_peak_importance_785=0.5
    width_ratio_pure_not_out_or_in_671=0.15
    width_ratio_pure_out_671=0.3
    width_ratio_pure_in_671=0.8
    large_peak_importance_671=0.5
    shift_value_position=0
    adjust_value_FWHM=0
    data_type='same_equipment'

else:
    raise ValueError('The mineral data corresponding to '+str(mineral_name)+' is not available!')

file_path_model=os.path.join(current_working_directory,model_folder_name,'pretrained_serds_backgroundrejection.h5')
model=tf.keras.models.load_model(file_path_model,compile=False)
database_path=os.path.join(current_working_directory,database_folder_name)

if data_type=='different_equipment':
    database_dataframe=pd.read_pickle(os.path.join(database_path,'Database.pkl'))
    ramanshift_785=database_dataframe.loc[0,'ramanshift_785']
    ramanshift_671=database_dataframe.loc[0,'ramanshift_671']
    try:
        testing_df=pd.read_csv(file,decimal='.',comment="#",header=None)
    except:
        raise ValueError('File loading failed')
    testing_ramanshift=np.array(testing_df.iloc[:,0])
    testing_intensity = np.array(testing_df.iloc[:,1])

    testing_ramanshift_copy=np.copy(testing_ramanshift)
    testing_intensity_copy=np.copy(testing_intensity)


    fun=sp.interpolate.interp1d(testing_ramanshift,testing_intensity,bounds_error=False,fill_value=0)

    testing_intensity_785=fun(ramanshift_785)
    testing_intensity_671=fun(ramanshift_671)

    spline_intensity_785=[]
    spline_intensity_671=[]
    spline_ramanshift_785=[]
    spline_ramanshift_671=[]


    spline_intensity_785.insert(0,testing_intensity_785[0])
    spline_intensity_785.append(testing_intensity_785[-1])
    spline_intensity_671.insert(0,testing_intensity_671[0])
    spline_intensity_671.append(testing_intensity_671[-1])



    spline_ramanshift_785.insert(0,ramanshift_785[0])
    spline_ramanshift_785.append(ramanshift_785[-1])
    spline_ramanshift_671.insert(0,ramanshift_671[0])
    spline_ramanshift_671.append(ramanshift_671[-1])


    spline_intensity_785=np.array(spline_intensity_785)
    spline_intensity_671=np.array(spline_intensity_671)   
    spline_ramanshift_785=np.array(spline_ramanshift_785)
    spline_ramanshift_671=np.array(spline_ramanshift_671)

    fun_785=sp.interpolate.interp1d(spline_ramanshift_785,spline_intensity_785) 
    fun_671=sp.interpolate.interp1d(spline_ramanshift_671,spline_intensity_671)     
    baseline_785 = fun_785(ramanshift_785)
    baseline_671 = fun_671(ramanshift_671)    



    fig,ax=plt.subplots()

    
    ax.plot(ramanshift_785,testing_intensity_785-baseline_785,linewidth=3,color='tab:blue',label='Pre-processed')
    ax.plot(ramanshift_671,testing_intensity_671-baseline_671,linewidth=3,color='tab:blue')
    ax.plot(testing_ramanshift_copy,testing_intensity_copy,linewidth=3,color='orange',linestyle='dashed',label='Raw')

    ax.set_ylabel('Intensity (arb. unit)',fontsize=40)
    ax.set_xlabel('Raman shift/cm⁻¹',fontsize=40)
    plt.xticks(fontsize=40) 
    plt.yticks(fontsize=40) 
    ax.set_xticks([500,1000,1500,2000,2500,3000,3500,4000])
    plt.subplots_adjust(left=0.107,right=0.995,bottom=0.13,top=0.98)
    ax.legend(fontsize=40)
    plt.show()

    testing_intensity_785=testing_intensity_785-baseline_785
    testing_intensity_671=testing_intensity_671-baseline_671

    testing_intensity_785=MinMaxNormalization(testing_intensity_785)

    if large_ramanshift_norm:
        testing_intensity_671=MinMaxNormalization(testing_intensity_671)

if data_type=='same_equipment':
    try:
        df_fingerprint_1=pd.read_csv(file_path_fingerprint_1, sep='\t', decimal=',')
        df_fingerprint_2=pd.read_csv(file_path_fingerprint_2, sep='\t', decimal=',')
        df_large_ramanshift=pd.read_csv(file_path_large_ramanshift, sep='\t', decimal=',')
    except:
        raise ValueError('File loading failed')
    intensity_785_1 = np.array(df_fingerprint_1.iloc[0:,2])
    intensity_785_2 = np.array(df_fingerprint_2.iloc[0:,2])
    intensity_671 = np.array(df_large_ramanshift.iloc[0:,2])
    wavelength = np.array(df_fingerprint_1.iloc[0:,1])

    fig,ax=plt.subplots()
    plot_intensity_785_1,plot_wavelength=SlicingPlusZScoreNormalization(intensity_785_1,wavelength,cutting_wavelength)
    plot_intensity_785_2,plot_wavelength=SlicingPlusZScoreNormalization(intensity_785_2,wavelength,cutting_wavelength)
    plot_intensity_671,plot_wavelength=SlicingPlusZScoreNormalization(intensity_671,wavelength,cutting_wavelength)
    ax.plot(plot_wavelength,plot_intensity_785_1,linewidth=2,label='$\mathregular{λ_{Ex.}}$ (783.9 nm)')
    ax.plot(plot_wavelength,plot_intensity_785_2,linewidth=2,label='$\mathregular{λ_{Ex.}}$ (784.5 nm)')
    ax.plot(plot_wavelength,plot_intensity_671,linewidth=2,label='$\mathregular{λ_{Ex.}}$ (671 nm)')
    ax.set_xlabel('Wavelength/nm',fontsize=40)
    ax.set_ylabel('Normalized intensity',fontsize=40)

    plt.xticks(fontsize=40) 
    plt.yticks(fontsize=40) 
    plt.subplots_adjust(left=0.084,right=0.971,bottom=0.13,top=0.98)
    ax.legend(fontsize=40)
    plt.show()
    
    testing_intensity_785,ramanshift_785=FingerprintProcessing(intensity_785_1,intensity_785_2,wavelength,cutting_wavelength,excitation_wavelength_785_1,model,correction_param,need_normalization_predicted_fingerprint,exist_peaks_fingerprint)

    testing_intensity_671,ramanshift_671=LargeRamanshiftProcessing(intensity_671,wavelength,correction_param,cutting_wavelength,excitation_wavelength_671,model,need_normalization_predicted_large_ramanshift,exist_peaks_large_Raman_shift)
    
    fig,ax=plt.subplots()
    ax.plot(ramanshift_785,testing_intensity_785,linewidth=2,color='tab:blue')
    ax.plot(ramanshift_671,testing_intensity_671,linewidth=2,color='tab:blue')
    ax.set_ylabel('Normalized intensity',fontsize=40)
    ax.set_xlabel('Raman shift/cm⁻¹',fontsize=40)
    plt.xticks(fontsize=40) 
    plt.yticks(fontsize=40) 
    plt.subplots_adjust(left=0.088,right=0.995,bottom=0.13,top=0.98)

    plt.show()

    
LoadingDatabaseAndIdentifying(database_path,ramanshift_785,ramanshift_671,testing_intensity_785,testing_intensity_671,deciding_fraction_785,deciding_fraction_671,width_ratio_pure_not_out_or_in_785,width_ratio_pure_out_785,width_ratio_pure_in_785,large_peak_importance_785,width_ratio_pure_not_out_or_in_671,width_ratio_pure_out_671,width_ratio_pure_in_671,large_peak_importance_671,shift_value_position,adjust_value_FWHM,False)

