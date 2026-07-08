#Author: Dhiraj Gokuladas
#Related publication: Gokuladas, D., Sohr, J., Braeuer, A. S., & Freyer, D. (2025). A Raman measurement and pre-processing method for the fast in situ identification of minerals. Minerals, 15(12), 1316.
#Python version: 3.6 or 3.9
import numpy as np
import pandas as  pd
from scipy.interpolate import interp1d
from pybaselines.whittaker import asls,arpls
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk

def Window(mineral_names):
    '''

    Parameters
    ----------
    mineral_names : NUMPY ARRAY
        THE MINERAL NAMES FOR COMBO BOX.

    Returns
    -------
    performing_mineral : STRING
       THE CHOSEN MINERAL.

    '''
    global performing_indices
    global performing_mineral
    performing_mineral="Mineral not selected!"
    win= tk.Tk()
    win.title('Choose')
    win.geometry("250x100")
    win.configure(bg="#b9a600")
    performing_indices=np.array([])
    style = ttk.Style()
    style.configure('TButton', font = ('calibri', 12, 'bold'),borderwidth = '4')
    style.map('TButton', foreground = [('active', '!disabled', 'green')],background = [('active', 'black')])

    style.configure("TCombobox", fieldbackground="lightgrey", foreground="red")   
    cb = ttk.Combobox(win, values=tuple(mineral_names))
    cb.set("Select a mineral")
    cb.pack()

    def ActionPerform():
        global perform
        global performing_mineral
        
        return_value=str(cb.get())
        if return_value in mineral_names:
            performing_mineral= return_value
        win.destroy() 
    
    perform_button = ttk.Button(win, text="OK",command=ActionPerform) 
    perform_button.pack(pady=10)   
    win.attributes('-topmost', True)

    win.mainloop()
    return performing_mineral

def MinMaxNormalization(intensity):
    '''

    Parameters
    ----------
    intensity : NUMPY ARRAY
        THE RAMAN SPECTRUM.

    Returns
    -------
    min_max_norm_intensity : NUMPY ARRAY
       THE MIN-MAX (0-1) NORMALIZED RAMAN SPECTRUM.

    '''
    min_max_norm_intensity = (intensity-np.min(intensity))/(np.max(intensity)-np.min(intensity))
    return min_max_norm_intensity


def ZscoreNormalization(intensity):
    '''

    Parameters
    ----------
    intensity : NUMPY ARRAY
        THE RAMAN SPECTRUM.

    Returns
    -------
    z_score_norm_intensity : NUMPY ARRAY
       THE Z-SCORE NORMALIZED RAMAN SPECTRUM.

    '''
    mean = np.mean(intensity)
    std_dev =np.std(intensity)
    z_score_norm_intensity = (intensity-mean)/std_dev
    return z_score_norm_intensity

def Negetive1Positive1Normalization(intensity):
    '''

    Parameters
    ----------
    intensity : NUMPY ARRAY
        THE RAMAN SPECTRUM.

    Returns
    -------
    neg_pos_norm_intensity : NUMPY ARRAY
        THE RAMAN SPECTRUM NORMALIZED BETWEEN -1 AND 1.

    '''
    neg_pos_norm_intensity = 2*((intensity-np.min(intensity))/(np.max(intensity)-np.min(intensity)))-1
    return neg_pos_norm_intensity

def ToRamanshift(wavelength,excitation_wavelength):
    '''

    Parameters
    ----------
    wavelength : NUMPY ARRAY
        THE WAVELENGTHS CORRESPONDING TO THE RAMAN SPECTRUM.
    excitation_wavelength : INTEGER
        THE EXCITATION WAVELENGTH AT WHICH THE RAMAN SPECTRUM WAS OBTAINED.

    Returns
    -------
    ramanshifts : NUMPY ARRAY
        THE RAMAN SHIFTS CORRESPONDING TO THE RAMAN SPECTRUM.

    '''
    ramanshifts = ((1/excitation_wavelength)-(1/wavelength))*(1e+7)
    return ramanshifts

def SlicingPlusZScoreNormalization(intensity,wavelength,cutting_wavelength):
    '''

    Parameters
    ----------
    intensity : NUMPY ARRAY
        THE RAMAN SPECTRUM.
    wavelength : NUMPY ARRAY
        THE WAVELENGTHS CORRESPONDING TO THE RAMAN SPECTRUM.
    cutting_wavelength : INTEGER
        THE WAVELENGTH FROM WHICH THE SLICING TO BE DONE.

    Returns
    -------
    intensity_new : NUMPY ARRAY
        THE SLICED AND Z-SCORE NORMALIZED RAMAN SPECTRUM.
    wavelength_new : NUMPY ARRAY
        THE WAVELENGTHS CORRESPONDING TO THE SLICED AND Z-SCORE NORMALIZED raman spectrum.

    '''
    
    intensity = ZscoreNormalization(intensity)
    
    f=interp1d(wavelength,intensity)
    wavelength_new=np.linspace(cutting_wavelength,wavelength[-1],1024)
    intensity_new=f(wavelength_new)
    return intensity_new,wavelength_new

def FingerprintProcessing(intensity_785_1,intensity_785_2,wavelength,cutting_wavelength,excitation_wavelength_785_1, model, correction_param, need_0_1_normalization_predicted_fingerprint,exist_peaks_fingerprint):
    '''

    Parameters
    ----------
    intensity_785_1 : NUMPY ARRAY
        THE RAMAN SPECTRUM CORRESPONDING TO THE FINGERPRINT REGION OBTAINED WITH FIRST NIR LASER WAVELENGTH (785nm).
    intensity_785_2 : NUMPY ARRAY
        THE RAMAN SPECTRUM CORRESPONDING TO THE FINGERPRINT REGION OBTAINED WITH SECOND NIR LASER WAVELENGTH (785nm).
    wavelength : NUMPY ARRAY
        THE WAVELENGTHS CORRESPONDING TO THE RAMAN SPECTRUM.
    cutting_wavelength : INTEGER
        THE WAVELENGTH FROM WHICH THE SLICING TO BE DONE.
    excitation_wavelength_785_1 : INTEGER
        THE WAVELENGTH CORRESPONDING TO FIRST NIR LASER (785nm).
    model : TENSORFLOW MODEL (.h5)
        THE TRAINED TENSORFLOW MODEL THAT TAKES SERDS SPECTRUM AS INPUT AND OUTPUTS PRE-PROCESSED FINGERPRINT REGION RAMAN SPECTRUM.
    correction_param : DICTIONARY
        THE INFORMATION ABOUT IF THE FLUORESCENCE CORRECTION NEED TO BE DONE; AND IF YES, FROM WHICH WAVELENGTH TO WHICH WAVELENGTH.
    need_0_1_normalization_predicted_fingerprint : BOOLIAN
        THE INFORMATION REGARDING IF THE PREDICTED INTENSITY OF FINGERPRINT REGION NEEDS TO BE NORMALIZED OR NOT BETWEEN 0 AND 1.
    exist_peaks_fingerprint : BOOLIAN
        IF PEAKS EXIST IN FINGERPRINT REGION OR NOT. IF NOT, THE PREDICTED INTENSITY WILL BE REPLACED WITH ZERO.  
    Returns
    -------
    predicted_intensity : NUMPY ARRAY
        THE PRE-PROCESSED RAMAN SPECTRUM CORRESPONDING TO THE FINGERPRINT REGION.
    ramanshift : NUMPY ARRAY
        THE RAMAN SHIFTS CORRESPONDING TO THE PRE-PROCESSED RAMAN SPECTRUM.

    '''

    exist_fluorescence=correction_param['exist_fluorescence_fingerprint']
    correction_needed_predicted_fingerprint=correction_param['correction_needed_predicted_fingerprint']
    

    
    intensity_785_1,_=SlicingPlusZScoreNormalization(intensity_785_1,wavelength,cutting_wavelength)
    intensity_785_2,wavelength=SlicingPlusZScoreNormalization(intensity_785_2,wavelength,cutting_wavelength)



    SERDS_spectrum = intensity_785_1-intensity_785_2
    
    SERDS_spectrum=Negetive1Positive1Normalization(SERDS_spectrum)
    
    baseline_SERDS_spectrum=asls(SERDS_spectrum,1e9,p=0.5,diff_order=3)[0]
    SERDS_spectrum=SERDS_spectrum-baseline_SERDS_spectrum



    SERDS_spectrum = np.reshape(SERDS_spectrum,[1,1024])
    predicted_intensity_raw = model.predict(SERDS_spectrum)[0]
    predicted_intensity_raw = predicted_intensity_raw[:,0]
    
    if exist_fluorescence:#When the fluorescence exist, a smaller 'lam' value is one way that could be used to remove any remaining fluorescence peak. But this step with lower 'lam' is not needed if the fluorescence region is cleared later by specifying region. Added this step for demonstration.
        baseline_predicted_intensity=arpls(predicted_intensity_raw,4e1,diff_order=3)[0]
    else:
        baseline_predicted_intensity=arpls(predicted_intensity_raw,diff_order=3)[0]# Just this step is needed in all cases if fluorescence containing regions are removed later.
    predicted_intensity=predicted_intensity_raw-baseline_predicted_intensity
    SERDS_spectrum = SERDS_spectrum[0,:]
    if correction_needed_predicted_fingerprint:#Clear the fluorescence region, when the previous baseline correction doesn't fully remove the fluorescence peaks. If this step is used, there is no need for previous arPLS step with lower 'lam' value. Only the normal arPLS step with default 'lam' is needed.
        correction_start_wavelength=correction_param['correction_start_wavelength']
        correction_end_wavelength=correction_param['correction_end_wavelength']
        start_idx = np.argmin(np.abs(wavelength-correction_start_wavelength))
        end_idx = np.argmin(np.abs(wavelength-correction_end_wavelength))
        predicted_intensity[start_idx:end_idx]=0
    ramanshift=ToRamanshift(wavelength,excitation_wavelength_785_1)
    if need_0_1_normalization_predicted_fingerprint:
        predicted_intensity=MinMaxNormalization(predicted_intensity)
    if not exist_peaks_fingerprint:
        predicted_intensity=np.zeros(len(ramanshift))
    predicted_intensity=predicted_intensity.astype("float64")
    ramanshift=ramanshift.astype("float64")
    return predicted_intensity,ramanshift
def CorrectFluorescence(correction_start_wavelength,correction_end_wavelength,wavelength,intensity):
    '''

    Parameters
    ----------
    correction_start_wavelength : INTEGER
        THE START WAVELENGTH AT WHICH THE CORRECTION STARTS IN THE RAMAN SPECTRUM.
    correction_end_wavelength : INTEGER
        THE START WAVELENGTH AT WHICH THE CORRECTION ENDS IN THE RAMAN SPECTRUM.
    wavelength : NUMPY ARRAY
        THE WAVELENGTHS CORRESPONDING TO THE RAMAN SPECTRUM.
    intensity : NUMPY ARRAY
        THE RAMAN SPECTRUM.

    Returns
    -------
    intensity : NUMPY ARRAY
        THE FLUORESCENCE CORRECTED RAMAN SPECTRUM.

    '''
    start_idx = np.argmin(np.abs(wavelength-correction_start_wavelength))
    end_idx = np.argmin(np.abs(wavelength-correction_end_wavelength))
    baseline_fluorescence=arpls(intensity[start_idx:end_idx],diff_order=2)[0]
    intensity[start_idx:end_idx]=baseline_fluorescence
    return intensity
def SpectrumShift(intensity,wavelength):
    '''

    Parameters
    ----------
    intensity : NUMPY ARRAY
        THE RAMAN SPECTRUM.
    wavelength : NUMPY ARRAY
        THE WAVELENGTHS CORRESPONDING TO THE RAMAN SPECTRUM.

    Returns
    -------
    intensity_1 : NUMPY ARRAY
        THE READJUSTED (INTERPOLATED AND FIXED TO LENGTH OF 1024) RAMAN SPECTRUM.
    intensity_2 : NUMPY ARRAY
        THE READJUSTED (INTERPOLATED AND FIXED TO LENGTH OF 1024) AND SHIFTED RAMAN SPECTRUM.
    wavelength_1 : NUMPY ARRAY
        THE WAVELENGTHS CORRESPONDING TO THE READJUSTED RAMAN SPECTRUM.
    wavelength_2 : NUMPY ARRAY
        THE WAVELENGTHS CORRESPONDING TO THE READJUSTED AND SHIFTED RAMAN SPECTRUM.

    '''
    f=interp1d(wavelength,intensity)
    wavelength=np.linspace(wavelength[0],wavelength[-1],1025)
    intensity=f(wavelength)
    intensity_1=intensity[1:]
    wavelength_1=wavelength[1:]
    intensity_1=ZscoreNormalization(intensity_1)
    intensity_2=intensity[0:1024]
    wavelength_2=wavelength[0:1024]
    intensity_2=ZscoreNormalization(intensity_2)
    return intensity_1, intensity_2, wavelength_1, wavelength_2
    
def LargeRamanshiftProcessing(intensity_671,wavelength, correction_param,cutting_wavelength,excitation_wavelength,model,need_0_1_normalization_predicted_large_ramanshift, exist_peaks_large_Raman_shift):
    '''

    Parameters
    ----------
    intensity_671 : NUMPY ARRAY
        THE RAMAN SPECTRUM CORRESPONDING TO THE LARGE RAMAN SHIFT REGION OBTAINED WITH RED LASER WAVELENGTH (671nm).
    wavelength : NUMPY ARRAY
        THE WAVELENGTHS CORRESPONDING TO THE RAMAN SPECTRUM.
    correction_param : DICTIONARY
        THE INFORMATION ABOUT IF THE FLUORESCENCE CORRECTION NEED TO BE DONE; AND IF YES, FROM WHICH WAVELENGTH TO WHICH WAVELENGTH.
    cutting_wavelength : INTEGER
        THE WAVELENGTH FROM WHICH THE SLICING TO BE DONE.
    excitation_wavelength : INTEGER
        THE WAVELENGTH CORRESPONDING TO RED LASER (671nm).
    model : TENSORFLOW MODEL (.h5)
        THE TRAINED TENSORFLOW MODEL THAT TAKES SERDS SPECTRUM AS INPUT AND OUTPUTS PRE-PROCESSED LARGE RAMAN SHIFT REGION RAMAN SPECTRUM.
    need_0_1_normalization_predicted_large_ramanshift : BOOLIAN
        THE  INFORMATION REGARDING IF THE PREDICTED INTENSITY OF LARGE RAMANSHIFT REGION NEEDS TO BE NORMALIZED OR NOT BETWEEN 0 AND 1.
    exist_peaks_large_Raman_shift : BOOLIAN
        IF PEAKS EXIST IN LARGE RAMAN SHIFT REGION OR NOT. IF NOT, THE PREDICTED INTENSITY WILL BE REPLACED WITH ZERO.  
    
    Returns
    -------
    predicted_intensity : NUMPY ARRAY
        THE PRE-PROCESSED RAMAN SPECTRUM CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    ramanshift : NUMPY ARRAY
        THE RAMAN SHIFTS CORRESPONDING TO THE PRE-PROCESSED RAMAN SPECTRUM.

    '''
    exist_fluorescence=correction_param['exist_fluorescence_large_raman_shift']
    correction_start_wavelength=correction_param['correction_start_wavelength']
    correction_end_wavelength=correction_param['correction_end_wavelength']
    intensity_671,wavelength=SlicingPlusZScoreNormalization(intensity_671,wavelength,cutting_wavelength)

    start_wavelength=778
    end_idx=np.argmin(np.abs(wavelength-(wavelength[0]+20)))
    middle_idx=int(end_idx/2)
    end_wavelength=wavelength[end_idx]
    wavelength_extrapolate=np.arange(start_wavelength,end_wavelength,1)
    
    f=interp1d([wavelength[middle_idx] ,wavelength[end_idx]],[intensity_671[middle_idx] ,intensity_671[end_idx]],fill_value="extrapolate")
    
    intensity_extrapolate = f(wavelength_extrapolate)
    wavelength_added=np.concatenate([wavelength_extrapolate,wavelength[end_idx:]])
    intensity_671_added=np.concatenate([intensity_extrapolate,intensity_671[end_idx:]])
    if exist_fluorescence:
        intensity_671_added=CorrectFluorescence(correction_start_wavelength,correction_end_wavelength,wavelength_added,intensity_671_added)
    intensity_671_added_1,intensity_671_added_2,wavelength_added_1,wavelength_added_2=SpectrumShift(intensity_671_added,wavelength_added)
    difference_spectrum = intensity_671_added_1-intensity_671_added_2
    baseline_difference_spectrum=asls(difference_spectrum,1e9,p=0.5,diff_order=3)[0]
    difference_spectrum=difference_spectrum-baseline_difference_spectrum
    difference_spectrum = np.reshape(difference_spectrum,[1,1024])
    predicted_intensity_raw = model.predict(difference_spectrum)[0]
    predicted_intensity_raw = predicted_intensity_raw[:,0]
    baseline_predicted_intensity=arpls(predicted_intensity_raw,diff_order=3)[0]
    predicted_intensity=predicted_intensity_raw-baseline_predicted_intensity
    difference_spectrum = difference_spectrum[0,:]
    f=interp1d(wavelength_added_1,predicted_intensity)
    predicted_intensity=f(wavelength)
    ramanshift=ToRamanshift(wavelength,excitation_wavelength)

    if need_0_1_normalization_predicted_large_ramanshift:
        predicted_intensity=MinMaxNormalization(predicted_intensity)
    if not exist_peaks_large_Raman_shift:
        predicted_intensity=np.zeros(len(ramanshift))
    predicted_intensity=predicted_intensity.astype("float64")
    ramanshift=ramanshift.astype("float64")
    return predicted_intensity,ramanshift
    