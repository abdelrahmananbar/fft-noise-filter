
import numpy as np
import matplotlib.pyplot as plt
import sounddevice as sd
from scipy.fftpack import fft

B=1024
t = np.linspace(0, 3, 12*B)

lefthand = np.array([164.81, 174.61, 196, 164.81, 196, 146.83, 130.81,146.83,164.81,146.83])
righthand = np.ones(np.shape(lefthand),dtype=int)*261.63

timedomain = np.array([0,0.3,0.5,0.8,1,1.2,1.4,1.8,2,2.3,2.7])

periodofpulse = np.array([0.2, 0.1, 0.2, 0.1, 0.1, 0.1, 0.2,0.1,0.2,0.1])

x = np.zeros(np.shape(t))
for i in range(len(lefthand)):
    f = np.sin(2 * np.pi * lefthand[i] * t) + np.sin(2 * np.pi * righthand[i] * t)
    alpha=np.reshape([np.logical_and(t >= timedomain[i],t <= (timedomain[i] + periodofpulse[i]))],np.shape(x))
    z = f * alpha
    x += z
N = 3*B
f = np. linspace(0 , 512 , int(N/2))
x_f = fft(x)
x_f = 2/N * np.abs(x_f [0:int(N/2)])
fn1 , fn2 = np. random. randint(0, 512, 2)
n = np.sin(2*np.pi*fn1*t)+np.sin(2*np.pi*fn2*t)
xn = x+n
xn_f = fft(xn)
xn_f = 2/N * np.abs(xn_f [0:int(N/2)])
V1=np.max(xn_f)
V2=np.where(xn_f==V1)[0][0]
V3=np.round(f[V2])
K1= xn-np.sin(2*np.pi*V3*t)
K1_f = fft(K1)
K1_f = 2/N * np.abs(K1_f [0:int(N/2)])
S1=np.max(K1_f)
S2=np.where(K1_f==S1)[0][0]
S3=np.round(f[S2])
Xf= K1-np.sin(2*np.pi*S3*t)
Xf_f = fft(Xf)
Xf_f = 2/N * np.abs(Xf_f [0:int(N/2)])
plt.subplot(3, 1,1)
plt.plot(t,x)
plt.title ('Time Domain of Pure song')
plt.xlabel ('Time')
plt.ylabel ('Amplitude')
plt.subplot(3, 1,2)
plt.plot(t,xn)
plt.title ('Time Domain of song with generated noise')
plt.xlabel ('Time')
plt.ylabel ('Amplitude')
plt.subplot(3, 1,3)
plt.plot(t,Xf)
plt.title ('Time Domain of filtered song')
plt.xlabel ('Time')
plt.ylabel ('Amplitude')
plt.figure()
plt.subplot(3, 1,1)
plt.plot(f,x_f)
plt.title('Frequency domain song')
plt.xlabel('Frequency in Hz')
plt.ylabel('Amplitude')
plt.subplot(3, 1,2)
plt.plot(f,xn_f)
plt.title('Frequency domain noise with song')
plt.xlabel('Frequency in Hz')
plt.ylabel('Amplitude')
plt.subplot(3, 1,3)
plt.plot(f,Xf_f)
plt.title('Frequency domain filtered song')
plt.xlabel('Frequency in Hz')
plt.ylabel('Amplitude')
sd.play(x,3*1024)
sd.wait()
sd.play(xn,3*1024)
sd.wait()
sd.play(Xf,3*1024)
