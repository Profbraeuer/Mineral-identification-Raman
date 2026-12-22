#Author: Dhiraj Gokuladas
#Related publication: A manuscript describing the identification method is currently under review. The full reference will be added here after publication.
#Python version: 3.6

import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
import pandas as pd
import math
import os
import time


def PseudoVoigtFourParameter(param,  nu, num_peaks):
    '''

    Parameters
    ----------
    param : NUMPY ARRAY
        THE PARAMETER ARRAY (1D ARRAY OF THE FORM[GAMMA, ALPHA, BETA, DELTA]).
    nu : NUMPY ARRAY
        THE RAMAN SHIFTS CORRESPONDNING TO WHICH THE MODELLED SPECTRUM NEEDS TO BE CREATED.
    num_peaks : INTEGER
        THE NUMBER OF PEAKS TO BE CONTAINED IN THE MODELLED SPECTRUM.

    Returns
    -------
    V : NUMPY ARRAY
       THE MODELLED SPECTRUM.

    '''
    
    gamma = np.array(param[0:num_peaks]).reshape((-1,1))
    alpha = np.array(param[num_peaks:(2*num_peaks)]).reshape((-1,1))
    beta = np.array(param[2*num_peaks:(3*num_peaks)]).reshape((-1,1))
    delta = np.array(param[3*num_peaks:(4*num_peaks)]).reshape((-1,1))
    G = (2/gamma)*np.sqrt(np.log(2)/math.pi)*np.exp(-np.log(2)*(((nu-delta)/(gamma/2))**2))
    L = (2/gamma)*(1/math.pi)*(1/((((nu-delta)/(gamma/2))**2)+1))
    V = alpha*((beta*G)+((1-beta)*L))
    return V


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
    intensity = (intensity-np.min(intensity))/(np.max(intensity)-np.min(intensity))
    return intensity


def MethodPeakPositionSingle(ramanshift,pure_peak_position_single,pure_intensity,mixture_intensity,which_type,deciding_fraction,mineral_name,width_ratio_pure_not_out_or_in,width_ratio_pure_out,width_ratio_pure_in,large_peak_importance,debug_needed,avg_resolution):
    '''

    Parameters
    ----------
    ramanshift : NUMPY ARRAY
        THE RAMAN SHIFTS CORRESPONDING TO THE RAMAN SPECTRUM.
    pure_peak_position_single : NUMPY ARRAY
        THE NUMBER OF PSEUDO-VOIGT PEAK POSITION CONTAINED IN THE MODELLED SPECTRUM.
    pure_intensity : NUMPY ARRAY
        THE MODELLED SPECTRUM.
    mixture_intensity : NUMPY ARRAY
        THE SAMPLE RAMAN SPECTRUM.
    which_type : INTEGER
        WHICH REGION UNDER CONSIDERATION. 785 FOR FINGERPRINT REGION, 671 FOR LARGE RAMAN SHIFT REGION.
    deciding_fraction : FLOAT
        THE I_d PARAMETER CORRESPONDING TO THE REGION UNDER CONSIDERATION.
    mineral_name : STRING
        THE NAME OF PURE MINERAL UNDER CONSIDERATION.
    width_ratio_pure_not_out_or_in : FLOAT
        THE F_sh PARAMETER CORRESPONDING TO THE REGION UNDER CONSIDERATION.
    width_ratio_pure_out : FLOAT
        THE F_ot PARAMETER CORRESPONDING TO THE REGION UNDER CONSIDERATION.
    width_ratio_pure_in : FLOAT
        THE F_in PARAMETER CORRESPONDING TO THE REGION UNDER CONSIDERATION.
    large_peak_importance : FLOAT
        THE L PARAMETER CORRESPONDING TO THE REGION UNDER CONSIDERATION.
    debug_needed : BOOLIAN
        IF DEBUG PLOTS ARE NEEDED OR NOT.
    avg_resolution : FLOAT
        THE AVERAGE PIXEL RESOLUTION OF THE REGION UNDER CONSIDERATION.

    Returns
    -------
    confidence_single : FLOAT
       THE CONFIDENCE OF EXISTENCE VALUE CORRESPONDING TO THE REGION UNDER CONSIDERATION.
    peak_exist : BOOLIAN
        THE MATCH EXIST BETWEEN MODELLED AND SAMPLED RAMAN SPECTRUM UNDER CONSIDERATION.
    checking_intensity : FLOAT
        THE INTENSITY AT WHICH WIDTH CHECKING OCCURED BETWEEN SAMPLE AND CONSIDERED MODELLED SPECTRUM IN THE REGION UNDER CONSIDERATION.
    '''
    if which_type==785 or which_type==671:
        print(mineral_name+' (Region: '+str(which_type)+')')
        ramanshift_reshaped=np.resize(ramanshift,(len(pure_peak_position_single),len(ramanshift)))

        pure_peak_positions_reshaped=np.reshape(pure_peak_position_single,(-1,1))
        indices=np.argmin(np.abs(ramanshift_reshaped-pure_peak_positions_reshaped),axis=1)
        sorting_increasing=np.argsort(pure_intensity[indices])

        mixture_peak_position_value=mixture_intensity[indices]
        max_value_mixture=np.max(mixture_intensity)
        max_value_pure=np.max(pure_intensity)
        pure_intensity_scaled=MinMaxNormalization(pure_intensity)
        pure_peak_position_value=pure_intensity_scaled[indices]
        min_pure_peak_height=deciding_fraction
        identification_limit=0.1
        nr_peaks_under_consider=len(pure_peak_position_value[pure_peak_position_value>=min_pure_peak_height])

        weight=(nr_peaks_under_consider*large_peak_importance)#Determining the weight for incrementing the attribute of large peaks
        

        window_length = np.argmin(np.abs(ramanshift-(ramanshift[0]+10+avg_resolution)))#10cm-1 is chosed because considering spectral resolution of spectrometer used for creating the database
        if (window_length%2)==0:
            window_length=window_length+1
        poly_order = 2

        if weight<=2:#Minimum value of weight should be 2
            weight=2

        peak_exist=False
        accepted_count=0
        rejected_count=0
        peaks_acepted=0

        all_peak_checking_entered=False
        info='Peaks accepted'

        should_only_consider_large_peaks=False
        all_large_peaks=[]
        accepted_peak_positions=[]
        rejected_peak_positions=[]

        if np.max(mixture_intensity[np.argmax(pure_intensity)])<identification_limit:
            peak_exist=False
            print('Rejected based on maximum peak intensity being less than the minimum peak height required')
            info='Rejected based on maximum peak intensity being less than the minimum peak height required'
        elif len(pure_peak_position_single)>1:
            all_peak_checking_entered=True
            for p in range(1,len(pure_peak_position_single)+1):
                next_maximum_index=sorting_increasing[-p]

                ratio=(mixture_peak_position_value/pure_peak_position_value)[next_maximum_index]

                if (p==1):  
                    first_ratio=ratio 
                    if (ratio<=0.5):
                        peaks_limit=0.1
                        
                        should_only_consider_large_peaks=True
                        
                    else:
                        peaks_limit=0.5
                        should_only_consider_large_peaks=False
                if pure_peak_position_value[next_maximum_index]>0.5:#Large peaks
  
                    if (ratio<peaks_limit):
                        
                        rejected_peak_positions.append(ramanshift[indices[next_maximum_index]])
                        rejected_count+=(2*weight)


   
                        if should_only_consider_large_peaks:
                            all_large_peaks.append(False)
                    else:
                        accepted_peak_positions.append(ramanshift[indices[next_maximum_index]])
                        accepted_count+=weight
                        peaks_acepted+=1

                        if should_only_consider_large_peaks:
                            all_large_peaks.append(True)


                elif pure_peak_position_value[next_maximum_index]>=min_pure_peak_height:#Small peaks

                    if (ratio<peaks_limit):


                        rejected_peak_positions.append(ramanshift[indices[next_maximum_index]])
                        rejected_count+=1

                    else:


                        accepted_peak_positions.append(ramanshift[indices[next_maximum_index]])
                        accepted_count+=1
                        peaks_acepted+=1


        all_large_peaks=np.array(all_large_peaks)
        if should_only_consider_large_peaks:
            if first_ratio>=0.1:
                if all_large_peaks.all():
                    peak_exist=True

                    print('Peaks accepted based on only large peaks')
                    info='Peaks accepted based on only large peaks'
                else:#Existence of mineral is rejected because not all the large peaks have intensity above 0.1
                    peak_exist=False

                    print('Peaks rejected as not all large peaks have ratio>=0.1')
                    info='Peaks rejected as not all large peaks have ratio>=0.1'
            else:#Existence of mineral is rejected because of the largest peak have intensity below 0.1
                peak_exist=False
                print('Peaks rejected based on only large peak (first ratio<0.1)')
                info='Peaks rejected based on only large peak (first ratio<0.1)'
        else:
            if all_peak_checking_entered:

                if accepted_count>=rejected_count:

                    peak_exist=True
                else:#Existence of mineral is rejected because accepted count attribute less than rejected count attribute
                    peak_exist=False
                    print('Rejected based on accepted less than or equal to rejected count')
                    info='Rejected based on accepted less than or equal to rejected count'
        
    if debug_needed and all_peak_checking_entered:
        fig,ax=plt.subplots()
        ax.plot(ramanshift,mixture_intensity,label='Unknown spectrum')    
        ax.plot(ramanshift,pure_intensity,label='Pure spectra')
        ax.hlines(deciding_fraction,ramanshift[0],ramanshift[-1],label='Deciding intensity')
        for app_idx,app_value in enumerate(accepted_peak_positions):
            if app_idx==0:
                ax.vlines(app_value,0,1,color='green',label='Accepted')
            else:
                ax.vlines(app_value,0,1,color='green')
        for rpp_idx,rpp_value in enumerate(rejected_peak_positions):
            if rpp_idx==0:
                ax.vlines(rpp_value,0,1,color='red',label='Rejected')
            else:
                ax.vlines(rpp_value,0,1,color='red')
        ax.set_ylabel('Normalized Intensity',fontsize=20)
        ax.set_xlabel('Ramanshift/cm-1',fontsize=20)
        ax.legend()
        plt.title('Match of intensity step ('+mineral_name+'(Region: '+str(which_type)+'nm))-Accepted and rejected peak positions',fontsize=20)
        plt.show()
    barplot_y_array = [accepted_count,rejected_count]
    barplot_x_array = ['Accepted count','Rejected count']
    if debug_needed:
        fig,ax=plt.subplots()
        ax.bar(barplot_x_array,barplot_y_array)
        ax.set_ylabel('Count value',fontsize=14)
        ax.set_xlabel('Decision factors',fontsize=14)
        ax.tick_params(labelsize=14)
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.05, 0.95, info, transform=ax.transAxes, fontsize=14,verticalalignment='top', bbox=props)
        plt.title('Match of intensity step ('+mineral_name+'-'+str(which_type)+')',fontsize=20)
        plt.show()
    

    if peak_exist:
        confidence_based_on_peaks_accepted=peaks_acepted*100/nr_peaks_under_consider
    else:
        confidence_based_on_peaks_accepted=0

    print('Confidence of considered region: '+str(confidence_based_on_peaks_accepted))
    max_peak_index_pure=np.argmax(pure_intensity)#Dominant peak position
    max_value_mixture=mixture_intensity[max_peak_index_pure]
    max_value_pure=pure_intensity[max_peak_index_pure]
    if peak_exist:
        info='Peaks accepted'
        multiple_peaks_in_mixture=False
        peak_exist=False
        
        min_height_needed=0.01 #This is given to prevent later when using half width intensity to cut a peak, it should not cut at a single point
        half_width_intensity=(pure_intensity*max_value_mixture/max_value_pure)[max_peak_index_pure]/2
        
        difference_pure=(pure_intensity*max_value_mixture/max_value_pure)-half_width_intensity


        sign_change_pure=np.where(np.diff(np.sign(difference_pure))!=0)[0]

        left_index_half_width_pure= sign_change_pure[sign_change_pure<=max_peak_index_pure][np.argmin(np.abs(sign_change_pure[sign_change_pure<=max_peak_index_pure]-max_peak_index_pure))]
        right_index_half_width_pure = sign_change_pure[sign_change_pure>=max_peak_index_pure][np.argmin(np.abs(sign_change_pure[sign_change_pure>=max_peak_index_pure]-max_peak_index_pure))]+1


        peaks_pure=sp.signal.find_peaks(pure_intensity[left_index_half_width_pure:right_index_half_width_pure],identification_limit,width=10,distance=10,prominence=0.025,rel_height=0.5)[0]+left_index_half_width_pure
        if len(peaks_pure)>1:#Moving to local minimum between borders of pure spectrum
            closest_index_pure=np.argmin(np.abs(peaks_pure-max_peak_index_pure))
            if closest_index_pure>0 and closest_index_pure<len(peaks_pure)-1:
                left_index_half_width_pure=peaks_pure[closest_index_pure-1]+np.argmin(pure_intensity[peaks_pure[closest_index_pure-1]:peaks_pure[closest_index_pure]])
                right_index_half_width_pure = peaks_pure[closest_index_pure]+np.argmin(pure_intensity[peaks_pure[closest_index_pure]:peaks_pure[closest_index_pure+1]])
            elif closest_index_pure==0:
                right_index_half_width_pure=peaks_pure[closest_index_pure]+np.argmin(pure_intensity[peaks_pure[closest_index_pure]:peaks_pure[closest_index_pure+1]])
            elif closest_index_pure==len(peaks_pure)-1:
                left_index_half_width_pure=peaks_pure[closest_index_pure-1]+np.argmin(pure_intensity[peaks_pure[closest_index_pure-1]:peaks_pure[closest_index_pure]])
            peaks_pure=peaks_pure[closest_index_pure] 
                
                
        if len(mixture_intensity[left_index_half_width_pure:right_index_half_width_pure])<2:#Left and right border too close
            peak_exist=False
            print('Rejected based on not having actual peaks in the pure peak region (left and right boundary too close)')
            info='Rejected based on not having actual peaks in the pure peak region (left and right boundary too close)'
            peaks_mixture=np.array([])
        else:
            
            if len(mixture_intensity[left_index_half_width_pure:right_index_half_width_pure])<window_length:

                window_length=int(len(mixture_intensity[left_index_half_width_pure:right_index_half_width_pure])/2)
                if window_length%2==0:

                        window_length=window_length+1
                if len(mixture_intensity[left_index_half_width_pure:right_index_half_width_pure])/2<3:

                    poly_order=window_length-1

            peaks_mixture=sp.signal.find_peaks(sp.signal.savgol_filter(mixture_intensity[left_index_half_width_pure:right_index_half_width_pure],window_length,poly_order),identification_limit,width=10,distance=10,prominence=0.025,rel_height=0.5)[0]+left_index_half_width_pure
            
        right_max_peak_index_pure=right_index_half_width_pure
        left_max_peak_index_pure=left_index_half_width_pure
        
        if len(peaks_mixture)!=0: #This case is to check if left and right slicing at half width intensity is actually possible or not in the mixture spectrum at pure peak position, when then number of mixture peaks within the pure peak boundary is greater than 0
            closest_index_mixture=np.argmin(np.abs(peaks_mixture-max_peak_index_pure))
            closest_index_pure=np.argmin(np.abs(peaks_pure-max_peak_index_pure))
            closest_peak_index_mixture=peaks_mixture[closest_index_mixture]
            difference_mixture=mixture_intensity-half_width_intensity
            sign_change_mixture=np.where(np.diff(np.sign(difference_mixture))!=0)[0]   
            
            if len(sign_change_mixture[sign_change_mixture<=max_peak_index_pure])==0:
                left_mixture_peak_cutting_not_happen=True
            else:
                left_mixture_peak_cutting_not_happen=False
            if len(sign_change_mixture[sign_change_mixture>=max_peak_index_pure])==0:
                right_mixture_peak_cutting_not_happen=True
            else:
                right_mixture_peak_cutting_not_happen=False
            
        if len(peaks_mixture)==0:#No actual peak within the border
            peak_exist=False
            print('Rejected based on not having actual peaks in the pure peak region')
            info='Rejected based on not having actual peaks in the pure peak region'
        elif left_mixture_peak_cutting_not_happen or right_mixture_peak_cutting_not_happen:#This is to reject case where the largest peak is not complete, like the case where, the input spectrum have the largest peak at extreme left or right indices
            peak_exist=False
            print('Rejected based on not having actual peaks (no possible slicing at half width intensity in mixture)')
            info='Rejected based on not having actual peaks (no possible slicing at half width intensity in mixture)'
        elif len(peaks_mixture)>1:
            
            multiple_peaks_in_mixture=True
            peak_exist=True
        else:
            peak_exist=True
        
        if debug_needed:
            
            fig,ax=plt.subplots()
            ax.plot(ramanshift,pure_intensity,label='Pure spectra')
            ax.plot(ramanshift,mixture_intensity,label='Mixture spectra')
            ax.plot(ramanshift[left_index_half_width_pure:right_index_half_width_pure],sp.signal.savgol_filter(mixture_intensity[left_index_half_width_pure:right_index_half_width_pure],window_length,poly_order),label='Smoothed Mixture spectra')
            ax.plot(ramanshift,pure_intensity*max_value_mixture/max_value_pure,label='Scaled pure spectra')
            ax.vlines(ramanshift[left_index_half_width_pure],0,1,color='black',linestyles='dashed')
            ax.vlines(ramanshift[right_index_half_width_pure],0,1,color='black',linestyles='dashed')
            ax.hlines(half_width_intensity,ramanshift[0],ramanshift[-1],color='red',linestyles='dashed',label='half width intensity')

            ax.scatter(ramanshift[peaks_mixture],mixture_intensity[peaks_mixture],color='tab:orange',label='Mixture peak (Based on smoothed mixture spectra)')

            ax.scatter(ramanshift[max_peak_index_pure],(pure_intensity*max_value_mixture/max_value_pure)[max_peak_index_pure],color='tab:red',label='Pure peak')
            ax.set_ylabel('Normalized Intensity',fontsize=20)
            ax.set_xlabel('Ramanshift/cm-1',fontsize=20)
            ax.legend(loc='upper right',fontsize=14)
            props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            ax.text(0.05, 0.95, info, transform=ax.transAxes, fontsize=14,verticalalignment='top', bbox=props)
            ax.tick_params(labelsize=20)
            plt.title('Match of dominant peaks step (Actual peaks checking) ('+mineral_name+'-(Region: '+str(which_type)+'nm))',fontsize=20)
            plt.show()
        if peak_exist:    
            
            info='Peaks accepted'

            left_index_half_width_mixture = sign_change_mixture[sign_change_mixture<=max_peak_index_pure][np.argmin(np.abs(sign_change_mixture[sign_change_mixture<=max_peak_index_pure]-max_peak_index_pure))]
            right_index_half_width_mixture = sign_change_mixture[sign_change_mixture>=max_peak_index_pure][np.argmin(np.abs(sign_change_mixture[sign_change_mixture>=max_peak_index_pure]-max_peak_index_pure))]+1
            if len(mixture_intensity[left_index_half_width_mixture:right_index_half_width_mixture])<window_length:
                window_length=int(len(mixture_intensity[left_index_half_width_mixture:right_index_half_width_mixture])/2)
                if window_length%2==0:
                    window_length=window_length+1
                if len(mixture_intensity[left_index_half_width_mixture:right_index_half_width_mixture])/2<3:
                    poly_order=window_length-1

            peaks_within_mixture_boundary=sp.signal.find_peaks(sp.signal.savgol_filter(mixture_intensity[left_index_half_width_mixture:right_index_half_width_mixture],window_length,poly_order),identification_limit,width=10,distance=10,prominence=0.025,rel_height=0.5)[0]+left_index_half_width_mixture
            

                
            if multiple_peaks_in_mixture:#Moving to local minimum between borders of mixture spectrum having more than 1 peaks between the borders
                if closest_index_mixture>0 and closest_index_mixture<len(peaks_mixture)-1:#Moving the pure peak borders to valley between borders in case of more than 2 peaks between borders in mixture spectrum
                    if peaks_mixture[closest_index_mixture-1]<max_peak_index_pure:
                        trough_1_index=peaks_mixture[closest_index_mixture-1]+np.argmin(mixture_intensity[peaks_mixture[closest_index_mixture-1]:max_peak_index_pure])
                    else:
                        trough_1_index=left_max_peak_index_pure
                    if max_peak_index_pure<peaks_mixture[closest_index_mixture+1]:
                        trough_2_index=max_peak_index_pure+np.argmin(mixture_intensity[max_peak_index_pure:peaks_mixture[closest_index_mixture+1]])
                    else:
                        trough_2_index=right_max_peak_index_pure
                    left_max_peak_index_pure=trough_1_index
                    right_max_peak_index_pure=trough_2_index

                    
                elif closest_index_mixture==0:#Moving to pure peak border to right valley between borders in mixture spectrum
                    if max_peak_index_pure<peaks_mixture[closest_index_mixture+1]:
                        trough_index=max_peak_index_pure+np.argmin(mixture_intensity[max_peak_index_pure:peaks_mixture[closest_index_mixture+1]])
                    else:
                        trough_index=right_max_peak_index_pure
                    right_max_peak_index_pure=trough_index
                elif closest_index_mixture==len(peaks_mixture)-1:#Moving to pure peak border to left valley between borders in mixture spectrum
                    if peaks_mixture[closest_index_mixture-1]<max_peak_index_pure:
                        trough_index=peaks_mixture[closest_index_mixture-1]+np.argmin(mixture_intensity[peaks_mixture[closest_index_mixture-1]:max_peak_index_pure])
                    else:
                        trough_index=left_max_peak_index_pure
                    left_max_peak_index_pure=trough_index
                trough_intensity=np.max(np.array([(pure_intensity*max_value_mixture/max_value_pure)[left_max_peak_index_pure],(pure_intensity*max_value_mixture/max_value_pure)[right_max_peak_index_pure],mixture_intensity[left_max_peak_index_pure],mixture_intensity[right_max_peak_index_pure]]))
                if trough_intensity>(pure_intensity*max_value_mixture/max_value_pure)[max_peak_index_pure]-min_height_needed:#Checking for existence of pure spectrum in mixture spectrum
                    half_width_intensity=0
                    peak_exist=False
                    print('Rejected based on highest border intensity above adjusted pure peak intensity-'+str(min_height_needed)+' (Trough peaks in mixture)')
                    info='Rejected based on highest border intensity above adjusted pure peak intensity-'+str(min_height_needed)+' (Trough peaks in mixture)'
                else:
                    half_width_intensity=trough_intensity
                    
            else:#Moving the pure peak borders to local minimmum between borders in case of just one peak between borders in mixture spectrum (second peak in mixture spectrum ouside the border)

                minimum_left_region_index = left_max_peak_index_pure+np.argmin(mixture_intensity[left_max_peak_index_pure:max_peak_index_pure+1])
                left_max_peak_index_pure=minimum_left_region_index
                minimum_right_region_index = max_peak_index_pure+np.argmin(mixture_intensity[max_peak_index_pure:right_max_peak_index_pure+1])
                right_max_peak_index_pure=minimum_right_region_index
                trough_intensity=np.max(np.array([(pure_intensity*max_value_mixture/max_value_pure)[left_max_peak_index_pure],(pure_intensity*max_value_mixture/max_value_pure)[right_max_peak_index_pure],mixture_intensity[left_max_peak_index_pure],mixture_intensity[right_max_peak_index_pure]]))
                if trough_intensity>(pure_intensity*max_value_mixture/max_value_pure)[max_peak_index_pure]-min_height_needed:
                    half_width_intensity=0
                    peak_exist=False
                    print('Rejected based on highest border intensity above adjusted pure peak intensity-'+str(min_height_needed)+' (Minimum peaks in mixture)')
                    info='Rejected based on highest border intensity above adjusted pure peak intensity-'+str(min_height_needed)+' (Minimum peaks in mixture)'
                else:
                    half_width_intensity=trough_intensity
                if (len(peaks_within_mixture_boundary)==1) and (peaks_mixture[closest_index_mixture] in peaks_within_mixture_boundary) and peak_exist:
                    half_width_intensity=(pure_intensity*max_value_mixture/max_value_pure)[max_peak_index_pure]/2

            
            
        
            if debug_needed:

                fig,ax=plt.subplots()
                ax.plot(ramanshift,pure_intensity,label='Pure spectra')
                ax.plot(ramanshift,mixture_intensity,label='Mixture spectra')
                ax.plot(ramanshift,pure_intensity*max_value_mixture/max_value_pure,label='Scaled pure spectra')
                ax.vlines(ramanshift[left_max_peak_index_pure],0,1,color='black',linestyles='dashed')
                ax.vlines(ramanshift[right_max_peak_index_pure],0,1,color='black',linestyles='dashed')
                ax.hlines(trough_intensity,ramanshift[0],ramanshift[-1],color='red',linestyles='dashed',label='Highest border intensity')
                ax.scatter(ramanshift[closest_peak_index_mixture],mixture_intensity[closest_peak_index_mixture],color='tab:orange',label='Mixture peak (based on smoothed mixture spectra)')
                ax.scatter(ramanshift[max_peak_index_pure],(pure_intensity*max_value_mixture/max_value_pure)[max_peak_index_pure],color='tab:red',label='Pure peak')
                ax.set_ylabel('Normalized Intensity',fontsize=20)
                ax.set_xlabel('Ramanshift/cm-1',fontsize=20)
                ax.legend(loc='upper right',fontsize=14)
                ax.tick_params(labelsize=20)
                props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
                ax.text(0.05, 0.95, info, transform=ax.transAxes, fontsize=14,verticalalignment='top', bbox=props)
                plt.title('Match of dominant peaks step (Highest border intensity wrt to scaled pure peak) ('+mineral_name+'-(Region: '+str(which_type)+'nm))',fontsize=20)
                plt.show()


        if peak_exist:#Calculating new left and right borders at new intensity calulated(checking intensity)
            
            info='Peaks accepted'
            difference_pure=(pure_intensity*max_value_mixture/max_value_pure)-half_width_intensity
            sign_change_pure=np.where(np.diff(np.sign(difference_pure))!=0)[0]
            left_max_peak_index_pure = sign_change_pure[sign_change_pure<=max_peak_index_pure][np.argmin(np.abs(sign_change_pure[sign_change_pure<=max_peak_index_pure]-max_peak_index_pure))]
            right_max_peak_index_pure = sign_change_pure[sign_change_pure>=max_peak_index_pure][np.argmin(np.abs(sign_change_pure[sign_change_pure>=max_peak_index_pure]-max_peak_index_pure))]+1
            
            
            difference_mixture=(mixture_intensity)-half_width_intensity
            sign_change_mixture=np.where(np.diff(np.sign(difference_mixture))!=0)[0]

            left_max_peak_index_mixture = sign_change_mixture[sign_change_mixture<=max_peak_index_pure][np.argmin(np.abs(sign_change_mixture[sign_change_mixture<=max_peak_index_pure]-max_peak_index_pure))]
            right_max_peak_index_mixture = sign_change_mixture[sign_change_mixture>=max_peak_index_pure][np.argmin(np.abs(sign_change_mixture[sign_change_mixture>=max_peak_index_pure]-max_peak_index_pure))]+1


            left_side_outside = left_max_peak_index_pure<left_max_peak_index_mixture
            right_side_outside=right_max_peak_index_pure>right_max_peak_index_mixture
            
            width_pure=ramanshift[right_max_peak_index_pure]-ramanshift[left_max_peak_index_pure]#Calculating width of pure and mixture spectrum based on the borders
            width_mixture=ramanshift[right_max_peak_index_mixture]-ramanshift[left_max_peak_index_mixture]
            both_outside_or_inside=False
            if left_side_outside and not right_side_outside:
                type='Left side of pure spectrum outside mixture spectrum'
            elif not left_side_outside and right_side_outside:
                type='Right side of pure spectrum outside mixture spectrum'
            elif left_side_outside and right_side_outside:
                type='Both side of pure spectrum outside mixture spectrum'
            elif not left_side_outside and not right_side_outside:
                type='Both side of pure spectrum inside mixture spectrum'
            if (left_side_outside and right_side_outside) or (not left_side_outside and not right_side_outside):
                both_outside_or_inside=True
                

            
            ratio_width=np.abs(width_mixture-width_pure)/width_pure#Calculating the width ratio

            delta_h=np.abs(np.max(mixture_intensity[left_max_peak_index_mixture:right_max_peak_index_mixture])-np.max((pure_intensity*max_value_mixture/max_value_pure)[left_max_peak_index_pure:right_max_peak_index_pure]))
            scaled_mixture_max_peak_in_region = np.max(mixture_intensity[left_max_peak_index_mixture:right_max_peak_index_mixture])
            if delta_h>0.25*scaled_mixture_max_peak_in_region:#Existence of pure spectrum in mixture spectrum is rejected as height difference between pure spectrum and mixture spectrum in the dominant peak region greater than limit
                peak_exist=False
                print('Rejected based on large height difference (>'+ str(0.25*scaled_mixture_max_peak_in_region)+')')
                info='Rejected based on large height difference (>'+ str(0.25*scaled_mixture_max_peak_in_region)+')'
            

            if peak_exist and not both_outside_or_inside:#Pure peak is shifted wrt mixture peak

                if width_mixture<width_pure:#Width of mixture peak less than pure peak
                    if ratio_width>width_ratio_pure_not_out_or_in:
                        peak_exist=False
                        print('Rejected based on peak width and pure spectrum peak is shifted wrt mixture spectrum')
                        info='Rejected based on peak width and pure spectrum peak is shifted wrt mixture spectrum'
            if peak_exist and both_outside_or_inside:

                if left_side_outside and right_side_outside:#Pure peak is outside
                    if ratio_width>width_ratio_pure_out:
                        peak_exist=False
                        print('Rejected based on peak width and pure spectrum peak is outside mixture spectrum')
                        info='Rejected based on peak width and pure spectrum peak is outside mixture spectrum'
                    else:
                        peak_exist=True
                else:

                    if ratio_width>width_ratio_pure_in:#Pure peak is inside
                        peak_exist=False
                        print('Rejected based on peak width and pure spectrum peak is inside mixture spectrum')
                        info='Rejected based on peak width and pure spectrum peak is inside mixture spectrum'
                    else:
                        peak_exist=True
               
            if debug_needed:
                fig,ax=plt.subplots()
                ax.plot(ramanshift,pure_intensity,label='Pure spectra')
                ax.plot(ramanshift,mixture_intensity,label='Mixture spectra')
                ax.plot(ramanshift,pure_intensity*max_value_mixture/max_value_pure,label='Scaled pure spectra')
                ax.vlines(ramanshift[left_max_peak_index_pure],0,1,color='green',linestyles='dashed')
                ax.vlines(ramanshift[right_max_peak_index_pure],0,1,color='green',linestyles='dashed')
                ax.vlines(ramanshift[left_max_peak_index_mixture],0,1,color='orange',linestyles='dashed')
                ax.vlines(ramanshift[right_max_peak_index_mixture],0,1,color='orange',linestyles='dashed')
                ax.hlines(half_width_intensity,ramanshift[0],ramanshift[-1],color='red',linestyles='dashed',label='Checking intensity')

                ax.hlines(half_width_intensity,ramanshift[left_max_peak_index_pure],ramanshift[right_max_peak_index_pure],color='green',linestyles='dashed',label='Scaled pure peak width')
                ax.hlines(half_width_intensity,ramanshift[left_max_peak_index_mixture],ramanshift[right_max_peak_index_mixture],color='orange',linestyles='dashed',label='Pure peak width')
                ax.set_ylabel('Normalized Intensity',fontsize=20)
                ax.set_xlabel('Ramanshift/cm-1',fontsize=20)
                ax.legend(loc='upper right',fontsize=14)
                ax.tick_params(labelsize=20)
                props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
                ax.text(0.05, 0.95, info+'\n'+type+'\n'+'Mixture width: '+str(width_mixture)+' Pure width: '+str(width_pure)+' Ratio: '+str(ratio_width), transform=ax.transAxes, fontsize=14,verticalalignment='top', bbox=props)
                plt.title('Match of width of dominant peaks step ('+mineral_name+'-(Region: '+str(which_type)+'nm))',fontsize=20)
                plt.show()
                
        
    if peak_exist:

        confidence_single=confidence_based_on_peaks_accepted
        checking_intensity=half_width_intensity
        print('Mineral accepted')
    else:
        confidence_single=0
        checking_intensity=0
        

    
    return confidence_single,peak_exist,checking_intensity


def MethodPeakPositionCombined(ramanshift_785,ramanshift_671,pure_peak_position_single_785,pure_peak_position_single_671,pure_intensity_785,pure_intensity_671,mixture_intensity_785,mixture_intensity_671,deciding_fraction_785,deciding_fraction_671,mineral_name,width_ratio_pure_not_out_or_in_785,width_ratio_pure_out_785,width_ratio_pure_in_785,large_peak_importance_785,width_ratio_pure_not_out_or_in_671,width_ratio_pure_out_671,width_ratio_pure_in_671,large_peak_importance_671,debug_needed,avg_resolution_785,avg_resolution_671):
    '''

    Parameters
    ----------
    ramanshift_785 : NUMPY ARRAY
        THE RAMAN SHIFTS CORRESPONDING TO THE FINGERPRINT REGION.
    ramanshift_671 : NUMPY ARRAY
        THE RAMAN SHIFTS CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    pure_peak_position_single_785 : NUMPY ARRAY
        THE NUMBER OF PSEUDO-VOIGT PEAK POSITION CONTAINED IN THE MODELLED SPECTRUM IN THE FINGERPRINT REGION.
    pure_peak_position_single_671 : NUMPY ARRAY
        THE NUMBER OF PSEUDO-VOIGT PEAK POSITION CONTAINED IN THE MODELLED SPECTRUM IN THE LARGE RAMAN SHIFT REGION.
    pure_intensity_785 : NUMPY ARRAY
        THE MODELLED SPECTRUM IN THE FINGERPRINT REGION.
    pure_intensity_671 : NUMPY ARRAY
        THE MODELLED SPECTRUM IN THE LARGE RAMAN SHIFT REGION.
    mixture_intensity_785 : NUMPY ARRAY
        THE SAMPLE RAMAN SPECTRUM IN THE FINGERPRINT REGION.
    mixture_intensity_671 : NUMPY ARRAY
        THE SAMPLE RAMAN SPECTRUM IN THE LARGE RAMAN SHIFT REGION.
    deciding_fraction_785 : FLOAT
        THE I_d PARAMETER CORRESPONDING TO THE FINGERPRINT REGION.
    deciding_fraction_671 : FLOAT
        THE I_d PARAMETER CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    mineral_name : STRING
        THE NAME OF PURE MINERAL UNDER CONSIDERATION.
    width_ratio_pure_not_out_or_in_785 : FLOAT
        THE F_sh PARAMETER CORRESPONDING TO THE FINGERPRINT REGION.
    width_ratio_pure_out_785 : FLOAT
        THE F_ot PARAMETER CORRESPONDING TO THE FINGERPRINT REGION.
    width_ratio_pure_in_785 : FLOAT
        THE F_in PARAMETER CORRESPONDING TO THE FINGERPRINT REGION.
    large_peak_importance_785 : FLOAT
        THE L PARAMETER CORRESPONDING TO THE FINGERPRINT REGION.
    width_ratio_pure_not_out_or_in_671 : FLOAT
        THE F_sh PARAMETER CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    width_ratio_pure_out_671 : FLOAT
        THE F_ot PARAMETER CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    width_ratio_pure_in_671 : FLOAT
        THE F_in PARAMETER CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    large_peak_importance_671: FLOAT
        THE L PARAMETER CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    debug_needed: BOOLIAN
        IF DEBUG PLOTS ARE NEEDED OR NOT.
    avg_resolution_785: FLOAT
        THE AVERAGE PIXEL RESOLUTION OF THE FINGERPRINT REGION.
    avg_resolution_671 : FLOAT
        THE AVERAGE PIXEL RESOLUTION OF THE LARGE RAMAN SHIFT REGION.
    Returns
    -------
    final_confidence : FLOAT
        THE CONFIDENCE OF EXISTENCE VALUE CORRESPONDING TO THE MINERAL UNDER CONSIDERATION.
    actual_percentage_671 : FLOAT
        THE ACTUAL PERCENTAGE THAT IS CALCULATED BASED ON THE SCALED PURE SPECTRUM INTENSITY IN THE FINGERPRINT REGION.
    actual_percentage_785 : FLOAT
        THE ACTUAL PERCENTAGE THAT IS CALCULATED BASED ON THE SCALED PURE SPECTRUM INTENSITY IN THE LARGE RAMAN SHIFT REGION.
    checking_intensity_785 : FLOAT
        THE INTENSITY AT WHICH WIDTH CHECKING OCCURED BETWEEN SAMPLE AND CONSIDERED MODELLED SPECTRUM IN THE FINGERPRINT REGION.
    checking_intensity_671 : FLOAT
       THE INTENSITY AT WHICH WIDTH CHECKING OCCURED BETWEEN SAMPLE AND CONSIDERED MODELLED SPECTRUM LARGE RAMAN SHIFT REGION.

    '''
    
    confidence_785,component_exist_785,checking_intensity_785=MethodPeakPositionSingle(ramanshift_785,pure_peak_position_single_785,pure_intensity_785,mixture_intensity_785,785,deciding_fraction_785,mineral_name,width_ratio_pure_not_out_or_in_785,width_ratio_pure_out_785,width_ratio_pure_in_785,large_peak_importance_785,debug_needed,avg_resolution_785)#Fingerprint region confidence calculation

    

    if len(pure_peak_position_single_671)>0:#Confidence of large Raman shift region is calculated when the number of pure pseudo-Voigt peaks in large Raman shift region is greater than 0
        confidence_671,component_exist_671,checking_intensity_671=MethodPeakPositionSingle(ramanshift_671,pure_peak_position_single_671,pure_intensity_671,mixture_intensity_671,671,deciding_fraction_671,mineral_name,width_ratio_pure_not_out_or_in_671,width_ratio_pure_out_671,width_ratio_pure_in_671,large_peak_importance_671,debug_needed,avg_resolution_671)#Large Raman shift region confidence calculation
    else:
        confidence_671=0
        component_exist_671=False
        checking_intensity_671=0



    actual_percentage_785=0
    actual_percentage_671=0
    
    if component_exist_785:
        
        max_idx_785_pure = np.argmax(pure_intensity_785)
        actual_percentage_785=mixture_intensity_785[max_idx_785_pure]*100#Actual percentage means the intensity of mixture spectrum at the maximum peak position of pure spectrum in percentage
        
    if component_exist_671:
        max_idx_671_pure = np.argmax(pure_intensity_671)
        actual_percentage_671=mixture_intensity_671[max_idx_671_pure]*100

        
    if component_exist_785 or component_exist_671:
        final_confidence=np.max([confidence_785,confidence_671])#Final confidence is maximum among fingerprint and large Raman shift region confidence

    else:
        final_confidence=0
        actual_percentage_671=0
        actual_percentage_785=0

    return final_confidence,actual_percentage_671,actual_percentage_785,checking_intensity_785,checking_intensity_671




def InterpolateValues(ramanshift,intensity,needed_pixels):
    '''

    Parameters
    ----------
    ramanshift : NUMPY ARRAY
        THE RAMAN SHIFT CORRESPONDING TO THE RAMAN SPECTRUM.
    intensity : 
        THE RAMAN SPECTRUM.
    needed_pixels : INTEGER
        THE NUMBER OF PIXELS NEEDED IN INTERPOLATION.
    Returns
    -------
    new_ramanshift : NUMPY ARRAY
       THE INTERPOLATED RAMAN SHIFT.
    new_intensity : NUMPY ARRAY
        THE INTERPOLATED INTENSITY.
    
    '''
    fun=sp.interpolate.interp1d(ramanshift,intensity)
    new_ramanshift=np.linspace(ramanshift[0],ramanshift[-1],needed_pixels)
    new_intensity=fun(new_ramanshift)
    return new_ramanshift,new_intensity

def HQI(mixture_itensity, pure_intensity, mean_center=False):
    '''

    Parameters
    ----------
    mixture_itensity: NUMPY ARRAY
        THE SAMPLE RAMAN SPECTRUM.
    pure_intensity: NUMPY ARRAY
        THE MODELLED RAMAN SPECTRUM.
    mean_center: BOOLIAN
        REQUIRE MEAN CENTERING OF DATA.
    
    Returns
    -------
    hqi: FLOAT
        THE HIT-QUALITY-INDEX OF MIXTURE INTENSITY AGAINST PURE INTENSITY.
    '''

    if mean_center:
        mixture_itensity = mixture_itensity - mixture_itensity.mean()
        pure_intensity = pure_intensity - pure_intensity.mean()

    denominator = np.dot(mixture_itensity, mixture_itensity) * np.dot(pure_intensity, pure_intensity)
     
    if denominator == 0:
        hqi = math.nan
    else:
        hqi = float(np.round((np.dot(mixture_itensity, pure_intensity) ** 2 / denominator),3))
    return hqi


def LoadingDatabaseAndIdentifying(database_path,ramanshift_785,ramanshift_671,predicted_intensity_785,predicted_intensity_671,deciding_fraction_785,deciding_fraction_671,width_ratio_pure_not_out_or_in_785,width_ratio_pure_out_785,width_ratio_pure_in_785,large_peak_importance_785,width_ratio_pure_not_out_or_in_671,width_ratio_pure_out_671,width_ratio_pure_in_671,large_peak_importance_671,shift_value_position,adjust_value_FWHM,debug_needed):
    '''

    Parameters
    ----------
    database_path : PATH
        THE PATH TO THE DATABASE FOLDER
    ramanshift_785 : NUMPY ARRAY
        THE RAMAN SHIFTS CORRESPONDING TO THE FINGERPRINT REGION.
    ramanshift_671 : NUMPY ARRAY
        THE RAMAN SHIFTS CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    predicted_intensity_785 : NUMPY ARRAY
        THE SAMPLE RAMAN SPECTRUM IN THE FINGERPRINT REGION.
    predicted_intensity_671 : NUMPY ARRAY
        THE SAMPLE RAMAN SPECTRUM IN THE LARGE RAMAN SHIFT REGION.
    deciding_fraction_785 : FLOAT
        THE DECIDING INTENSITY PARAMETER CORRESPONDING TO THE FINGERPRINT REGION.
    deciding_fraction_671 : FLOAT
        THE DECIDING INTENSITY PARAMETER CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    mineral_name : STRING
        THE NAME OF PURE MINERAL UNDER CONSIDERATION.
    width_ratio_pure_not_out_or_in_785 : FLOAT
        THE F_sh PARAMETER CORRESPONDING TO THE FINGERPRINT REGION.
    width_ratio_pure_out_785 : FLOAT
        THE F_ot PARAMETER CORRESPONDING TO THE FINGERPRINT REGION.
    width_ratio_pure_in_785 : FLOAT
        THE F_in PARAMETER CORRESPONDING TO THE FINGERPRINT REGION.
    large_peak_importance_785 : FLOAT
        THE L PARAMETER CORRESPONDING TO THE FINGERPRINT REGION.
    width_ratio_pure_not_out_or_in_671 : FLOAT
        THE F_sh PARAMETER CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    width_ratio_pure_out_671 : FLOAT
        THE F_ot PARAMETER CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    width_ratio_pure_in_671 : FLOAT
        THE F_in PARAMETER CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    large_peak_importance_671: FLOAT
        THE L PARAMETER CORRESPONDING TO THE LARGE RAMAN SHIFT REGION.
    shift_value_position : FLOAT
        ADJUSTMENT NEEDED FOR PURE MODELLED INTENSITY PEAK POSITIONS.
    adjust_value_FWHM : FLOAT
        ADJUSTMENT NEEDED FOR PURE MODELLED INTENSITY PEAK WIDTHS.
    debug_needed: BOOLIAN
        IF DEBUG PLOTS ARE NEEDED OR NOT.
    Returns
    -------
    mineral_array : NUMPY ARRAY
        THE MINERAL NAMES IN THE DATABASE.
    method_peak_position_confidence : NUMPY ARRAY
        THE CONFIDENCE VALUE OF EACH MINERAL IN THE DATABASE.
    minerals_exist_in_fingerprint : NUMPY ARRAY
        THE IDENTIFIED MINERAL NAMES IN THE FINGERPRINT REGION.
    minerals_exist_in_large_ramanshift : NUMPY ARRAY
        THE IDENTIFIED MINERAL NAMES IN THE LARGE RAMAN SHIFT REGION.
    '''
    
    combined_path=os.path.join(database_path,'Database.pkl')#Loading Database

    df=pd.read_pickle(combined_path)

    
    exist_peak_671=np.max(predicted_intensity_671)>0.1
    exist_peak_785=np.max(predicted_intensity_785)>0.1

    avg_resolution_785=np.mean(ramanshift_785[1:]-ramanshift_785[0:-1])
    avg_resolution_671=np.mean(ramanshift_671[1:]-ramanshift_671[0:-1])
    if adjust_value_FWHM<0:
        factor=1.5#For making the border finding at an intensity and peak detection more accurate when the peak width is decreased
    else:
        factor=1
    ramanshift_785,predicted_intensity_785=InterpolateValues(ramanshift_785,predicted_intensity_785,int(factor*10000))#For making the border finding at an intensity more accurate
    ramanshift_671,predicted_intensity_671=InterpolateValues(ramanshift_671,predicted_intensity_671,int(factor*10000))

    if exist_peak_785:
        predicted_intensity_785=MinMaxNormalization(predicted_intensity_785)#For removing small changes in maximum and minimum intensity after interpolation
    if exist_peak_671:
        predicted_intensity_671=MinMaxNormalization(predicted_intensity_671)
        
    mineral_array=[]
    method_peak_position_confidence=[]
    


    not_exist_peak_array=[]
    
    intensity_new_algo_785=[]
    intensity_new_algo_671=[]
    confidence_new_algo=[]
    mineral_name_new_algo=[]
    checking_intensity_new_algo_785=[]
    checking_intensity_new_algo_671=[]
    delta_785_all=[]
    delta_671_all=[]
    fitted_785_all=[]
    fitted_671_all=[]
    database_index_all=[]
    fitted_new_algo_785=np.zeros(len(ramanshift_785))
    fitted_new_algo_671=np.zeros(len(ramanshift_671))
    hqi_all_785=[]
    hqi_all_671=[]
    minerals_exist_in_fingerprint=[]
    minerals_exist_in_large_ramanshift=[]
    total_time=0
    for i in range(len(df)):
        
        start_time=time.time()
        mineral_array.append(df['mineral_name'][i])#Reading database
        gamma_785=np.array(df['gamma_785'][i])
        alpha_785=np.array(df['alpha_785'][i])
        beta_785=np.array(df['beta_785'][i])
        delta_785=np.array(df['delta_785'][i])
        gamma_671=np.array(df['gamma_671'][i])
        alpha_671=np.array(df['alpha_671'][i])
        beta_671=np.array(df['beta_671'][i])
        delta_671=np.array(df['delta_671'][i])
        ex_wl_785=df.loc[i,'ex_wavelength_785']
        ex_wl_671=df.loc[i,'ex_wavelength_671']
        

        delta_785=delta_785+shift_value_position
        delta_671=delta_671+shift_value_position
        gamma_785=gamma_785+adjust_value_FWHM
        gamma_671=gamma_671+adjust_value_FWHM
        param_785=np.concatenate([gamma_785,alpha_785,beta_785,delta_785])
        param_671=np.concatenate([gamma_671,alpha_671,beta_671,delta_671])
        V_all_785=PseudoVoigtFourParameter(param_785,ramanshift_785,len(gamma_785))#Finding pure modelled spectra from pseudo-Voigt paramaters
        V_all_671=PseudoVoigtFourParameter(param_671,ramanshift_671,len(gamma_671))
        fitted_785=np.sum(V_all_785,axis=0)
        fitted_671=np.sum(V_all_671,axis=0)
        if len(delta_785)>0:
            fitted_785=MinMaxNormalization(fitted_785)#For making the minimum and maximum of all pure modelled spectra same
        if len(delta_671)>0:
            fitted_671=MinMaxNormalization(fitted_671)


        
        confidence,percentage_671,percentage_785,checking_intensity_785,checking_intensity_671=MethodPeakPositionCombined(ramanshift_785,ramanshift_671,delta_785,delta_671,fitted_785,fitted_671,predicted_intensity_785,predicted_intensity_671,deciding_fraction_785,deciding_fraction_671,df['mineral_name'][i],width_ratio_pure_not_out_or_in_785,width_ratio_pure_out_785,width_ratio_pure_in_785,large_peak_importance_785,width_ratio_pure_not_out_or_in_671,width_ratio_pure_out_671,width_ratio_pure_in_671,large_peak_importance_671,debug_needed,avg_resolution_785,avg_resolution_671)#Computing confidence of pure spectra in mixture spectra
        end_time=time.time()
        print('Elapsed time of '+str(mineral_array[-1]))
        print(end_time-start_time)
        total_time=total_time+(end_time-start_time)
        hqi_all_785.append(HQI(predicted_intensity_785,fitted_785,mean_center=False))
        hqi_all_671.append(HQI(predicted_intensity_671,fitted_671,mean_center=False))

        if len(delta_671)==0:
            not_exist_peak_array.append(True)
        else:
            not_exist_peak_array.append(False)
        if confidence>0:
   
            fitted_new_algo_785=np.maximum(fitted_new_algo_785,(fitted_785*percentage_785/100))
            fitted_new_algo_671=np.maximum(fitted_new_algo_671,(fitted_671*percentage_671/100))
            
            fitted_785_all.append(fitted_785)
            fitted_671_all.append(fitted_671)
            
            intensity_new_algo_785.append(fitted_785*percentage_785/100)
            intensity_new_algo_671.append(fitted_671*percentage_671/100)
            confidence_new_algo.append(confidence)

            checking_intensity_new_algo_785.append(checking_intensity_785)
            checking_intensity_new_algo_671.append(checking_intensity_671)
            mineral_name_new_algo.append(df['mineral_name'][i])
            delta_785_all.append(delta_785)
            delta_671_all.append(delta_671)
            
            database_index_all.append(i)
            if percentage_785>0:
                minerals_exist_in_fingerprint.append(str(mineral_array[-1]))
            if percentage_671>0:
                            minerals_exist_in_large_ramanshift.append(str(mineral_array[-1]))

        method_peak_position_confidence.append(confidence)
    method_peak_position_confidence=np.array(method_peak_position_confidence)

    
    not_exist_peak_array=np.array(not_exist_peak_array)




    mineral_array=np.array(mineral_array,dtype='str')
    
    minerals_exist_in_fingerprint=np.array(minerals_exist_in_fingerprint,dtype='str')
    minerals_exist_in_large_ramanshift=np.array(minerals_exist_in_large_ramanshift,dtype='str')

    intensity_new_algo_785=np.array(intensity_new_algo_785)
    intensity_new_algo_671=np.array(intensity_new_algo_671)
    
    fitted_785_all=np.array(fitted_785_all)
    fitted_671_all=np.array(fitted_671_all)
    database_index_all=np.array(database_index_all)
    

    method_peak_position_confidence=method_peak_position_confidence.astype("float64")
        
    

    debug_needed=True
    if debug_needed:

        fig,ax=plt.subplots()
        color_list=['tab:blue', 'tab:orange', 'tab:green','gold', 'tab:red', 'tab:purple', 'tab:brown', 'tab:pink','coral', 'turquoise', 'tab:olive', 'tab:cyan','greenyellow']
        ax.plot(ramanshift_785,predicted_intensity_785,color=color_list[0],linewidth=2,label=r"$S_{sample}(\bar{\nu})$")
        ax.plot(ramanshift_671,predicted_intensity_671,color=color_list[0],linewidth=2)

        for i in range(len(confidence_new_algo)):
            if np.max(intensity_new_algo_785[i])>0:
                
                delta_785_idx=np.argmin(np.abs(ramanshift_785-np.reshape(np.array(delta_785_all[i]),(-1,1))),axis=1)
                delta_785_idx=delta_785_idx[fitted_785_all[i][delta_785_idx]>=deciding_fraction_785]
            if np.max(intensity_new_algo_671[i])>0:   
                delta_671_idx=np.argmin(np.abs(ramanshift_671-np.reshape(delta_671_all[i],(-1,1))),axis=1)
                delta_671_idx=delta_671_idx[fitted_671_all[i][delta_671_idx]>=deciding_fraction_671]
                
            ax.plot(ramanshift_785,intensity_new_algo_785[i],color=color_list[database_index_all[i]+1],linewidth=2,linestyle='dashed',label=rf"$R_{{i={database_index_all[i]}({mineral_name_new_algo[i]}),scaled}}(\bar{{\nu}})$"+'\n'+rf"$(P_{{i={database_index_all[i]}({mineral_name_new_algo[i]})}}={str(round(confidence_new_algo[i],2))}\%)$")
            ax.plot(ramanshift_671,intensity_new_algo_671[i],color=color_list[database_index_all[i]+1],linewidth=2,linestyle='dashed')
            if np.max(intensity_new_algo_785[i])>0:
                ax.scatter(ramanshift_785[delta_785_idx],intensity_new_algo_785[i][delta_785_idx],color=color_list[database_index_all[i]+1],s=30)
            if np.max(intensity_new_algo_671[i])>0:   
                ax.scatter(ramanshift_671[delta_671_idx],intensity_new_algo_671[i][delta_671_idx],color=color_list[database_index_all[i]+1],s=30)

    print('HQI fingerprint')
    print(hqi_all_785)
    print('HQI large Raman shift')
    print(hqi_all_671)
    print('Final confidence')
    print(mineral_array)
    print(np.round(method_peak_position_confidence,2))
    print('Total time')
    print(total_time)

    if debug_needed:
        ax.legend(fontsize=25)
        plt.xticks(fontsize=25) 
        plt.yticks(fontsize=25) 
        ax.set_ylabel('Normalized intensity',fontsize=25)
        ax.set_xlabel('Raman shift/cm⁻¹',fontsize=25)
        plt.subplots_adjust(left=0.06,right=0.995,bottom=0.09,top=0.98)

        plt.show()
    return mineral_array, method_peak_position_confidence, minerals_exist_in_fingerprint, minerals_exist_in_large_ramanshift


