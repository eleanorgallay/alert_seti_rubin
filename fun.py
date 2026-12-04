# Eleanor's functions module for the transit zones project!

# imports

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.signal import lombscargle

# Defining functions 

def sinet(t, *params):                  # sine fit with any number of terms
    result = np.zeros_like(t, dtype=float)
    c = params[-1]

    for i in range(0, len(params) - 1, 3):
        a, w, d = params[i:i+3]
        result += a * np.sin(w*t - d)

    return result + c


def fit(x, A, d):                       # fits sine curve
    x = np.radians(x)
    return A * np.sin(x - d)


def fit2(x, A, d, c):                   # fits sine curve + offset
    x = np.radians(x)

    return A * np.sin(x - d) + c


def TZ_calc(R_p, a, R_s):              # my updated transit zone angle calculation
    """
    Calculates the transit zone angle
    R_p: Planetary radius
    a: Sun-planet distance
    R_s: Solar radius
    returns: transit zone angle in degrees
    """
    return np.degrees(2.0 * (np.arcsin((R_s - R_p)/a))) 


def periodogramfit(t, y, p0=[]):

    """ 
    This function takes in time and y values, as well as initial guess parameters if available, 
    and fits a sum of sine functions using SciPy's curve_fit tool. If no parameters are given,
    the function uses a periodogram to guess the most probable frequency and fits a single sine 
    curve of the form y = asin(wt - d). If a set of 3n+1 parameters are given (of the form 
    [a, w, d, a2, w2, d2, ..., c]) the function will fit a sum of n sine curves. In any case, the
    function first shifts the t values by subtracting the minimum time before fitting, but returns 
    both shifted and unshifted best fit parameters. 


    Inputs are
    t: an array of time values (or could be any x values)
    y: an array of y values for fitting 
    p0: list of guess parameters for the fit. 
        Either this will be an empty set, in which case the function will make a guess at the most 
        likely frequency for the sine fit using a periodogram, or it will be a set of 3n+1 values 
        for a sine fit with n terms. The set of guess parameters in the latter case takes the form 
        p0 = [amplitude, frequency, phase offset, amp2, freq2, phas2, amp3, freq3, phas3, ..., constant vertical offset]
    
    Outputs are
    y_fit: a list of best fit y values corresponding to each input time (or other x) value
    popt_og: a list of best fit parameters for the data
    popt: a list of best fit parameters for the shifted data (where time is relative to the first t value)

    """

    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    tshift = t - t.min()                               # subtracting the minimum time, so that the times are days since t0
    
    if len(p0) == 0:
        w_grid = np.linspace(0.001, 10, 10000)          # 10000 possible frequencies to test!

        power = lombscargle(tshift, y - np.mean(y), w_grid)  # looks for periodic signals with Lomb–Scargle periodogram 
        peaks, _ = find_peaks(power)                    # identifies local maxima in the periodogram

        # selects the strongest frequency
        peak = peaks[np.argmax(power[peaks])]
        frequency = w_grid[peak]

        # constructs initial parameters for a sum of sine waves at these top frequencies
        p0.extend([np.std(y) / 5, frequency, 0]) # amplitude, frequency, phase offset guesses for the first sine term
        p0.append(np.mean(y)) # vertical offset

    # fits all n sine waves
    popt, pcov = curve_fit(sinet, tshift, y, p0=p0, maxfev=200000)
    
    # now we get back to the parameterized fit with orginal (unshifted) times
    popt_og = popt.copy()

    for j in range(0, len(popt) - 1, 3):
        w = popt[j + 1]
        popt_og[j + 2] = popt[j + 2] + w * t.min()

    # rounding best fit parameters to 8 decimal places
    for idx, i in enumerate(popt_og):
        popt_og[idx] = round(i, 8)

    for idx, i in enumerate(popt):
            popt[idx] = round(i, 8)

    y_fit = sinet(t, *popt_og)

    return y_fit, popt_og, popt

def linearfit(t, y):

    """ 
    This function takes in time and y values, and fits a line using NumPy's polyfit tool with degree 1. 

    Inputs are
    t: an array of time values (or could be any x values)
    y: an array of y values for fitting 
    
    Outputs are
    y_linearfit: a list of best fit y values corresponding to each input time (or other x) value
    slope: best fit slope value
    intercept: best fit intercept value

    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    tshift = t - t.min()  

    slope, shiftedintercept = np.polyfit(tshift, y, 1)

    intercept = shiftedintercept - slope * t.min()

    y_linearfit = slope * t + intercept

    return y_linearfit, slope, intercept

def polynomfit(x, y, error):

    """ 
    This function takes in x and y values, and fits a polynomial using NumPy's polyfit tool.
    We iterate, fitting an nth degree polynomial until the rmse falls below the specified error limit.

    Inputs are
    x: an array of time values (or could be any x values)
    y: an array of y values for fitting 
    error: a floating point limit for how small the rmse should be for the fit to converge 

    Outputs are
    ypars: a list of parameters for the best-fit
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n = 1
    while True:
        ypars = np.polyfit(x, y, n)
        yfun = np.poly1d(ypars)
        yfit = yfun(x)
        # calculating rms error
        rmse = np.sqrt(np.mean((y - yfit) ** 2))
        print(f'n = {n}, rmse = {rmse}')


        if rmse < error:
            print(f'Stopped at {n} degree polynomial')
            print(f'Best fit RMSE: {rmse} degrees')
            break
        else:
             n += 1


    return ypars


def sinefit(x, y, error):

    """ 
    Fitting some xy data using a sum of sines

    Here's how it goes: we start by fitting y(x) with a single sine term (yfit).
    We use the periodogramfit function to guess at the best frequency using a periodogram. 
    We keep the best fit parameters for future use...
    To determine how good our fit is, we calculate the Root Mean Squared Error (rmse). 
    If rmse is good enough (less than the error we specify), we stop here and save our optimal parameters.
    Otherwise, we take the residual (y - yfit) and fit it with a single sine term (rfit) again with
    the periodogram guess of best frequency.
    We keep the original best fit parameters from the first sine term and append the next set of parameters for the 
    residual fit, and the vertical shift term becomes the sum of the two.
    Now we can iterate and calculate the rms error for our two sine term fit, and then take the residual again to get
    the next term, recalculate rmse, and so on, until the fit converges and we get an 
    rmse < half the standard deviation of the transit zone width in degrees.
    At this point, we save best fit parameters and we're done!


    Inputs are
    x: an array of time values (or could be any x values)
    y: an array of y values 
    error: a floating point limit for how small the rmse should be for the fit to converge
    
    Outputs are
    ypars: a list of parameters for the best-fit sum of sines, of the form [amplitude, frequency, phase offset, amp2, freq2, phas2, amp3, freq3, phas3, ..., constant vertical offset]
    npars: a list of best fit parameters for each successive iteration of fitting (the first element will be a list of best-fit parameters for the initial single sine term, etc.)

    """

    ypars = []      # to be filled with best-fit parameters
    npars = []      # to be filled with best-fit parameters for each iteration

    n = 1           # start by fitting a single sine term
    p0 = []         # start with no initial parameters

    while True:

        if len(p0) == 0:
            try:
                yfit, popt_og, popt = periodogramfit(x, y, p0=p0)
                p0 = list(popt_og) 
                const = p0[-1]

            except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                print(f"Fit failed at n={n}: {e}")
                break
        else:
            yfit = sinet(x, *p0)
            const = p0[-1]
    
        # calculating rms error
        rmse = np.sqrt(np.mean((y - yfit) ** 2))
        print(f'n = {n}, rmse = {rmse}')
        
        if rmse < error:                                                         # if we've converged...
            print(f'Stopped at {n} sine terms')
            print(f'Best fit RMSE: {rmse} degrees')
            ypars = p0                                                         # saving best fit parameters
            break                                                               # stopping

        if n == 500:                                                            # if we haven't converged by 500 sine terms...
            print(f'Did not converge. Stopped at {n} sine terms.')
            break                                                               # stopping

        else:
            residual = y - yfit                                              # taking residual
            try: 
                rfit, rpopt_og, rpopt = periodogramfit(x, residual, p0=[])

            except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                print(f"Residual Fit failed at n={n}: {e}")
                break

            p0 = p0[:-1]                # removing the constant vertical offset from our current list of parameters
            p0.extend(rpopt_og)         # adding the next sine term parameters from the residual fit
            p0[-1] += const             # adding together the two vertical shift terms 

            npars.append(p0)

            n += 1

    return ypars, npars
