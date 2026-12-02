import numpy as np
import cv2 as cv2
import matplotlib.pyplot as plt
'''
Defogger
Haze model
I(x) = J(x).t(x) - A.(1-t(x))

I(x) is the image the camera sees 
J(x) is the real image/ original one
t(x) - transmission estimate - which parts of the
image are hazed and which are not - it is a matrix

normal objects have a one darker channel but pathces of the image all covered in
atmospheric light have don't have one darker object - the 3 RGB channels have similar values
'''

def DarkChannel(image):
    # find the least channel value per pixel
    h, w, c = image.shape
    image_new = np.array([[min(image[i][j]) for j in range(w)] for i in range(h)])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(15, 15))
    # why erosion - get the minimum value per region because the haze's smallest value
    # will be higher than the obj's obj -> [10, 200,100] and haze -> [190, 180, 185] - more closer R,G,B values
    dark = cv2.erode(image_new, kernel)
    return dark

def find_Atm_light(im):
    size = np.prod(im.shape[:2]) # this is the product of all elements in the array
    dc = DarkChannel(im)
    dc = dc.flatten()

    number = size // 1000
    indexes = dc.argsort()[-max(number, 1):] # we sort and get the indxs of the highest pixel values

    # reshape (-1, 3) gets the reshapes in Nx3 dimension and finds the N by itself
    # matrix[indexes] -> get the elements behind these indexes
     
    A = np.mean(im.reshape(-1, 3)[indexes], axis=0, keepdims=True)
    # value = np.mean([dc[dc_vec[i]] for i in range(number)])
    return A

def transmission(im, omega):
    A = find_Atm_light(im)
    normI = im / A 
    '''
    Transmission Map
    we express the image intensity relative to the atmospheric intensity
    to see the % of the atm light to the image light - then we find the DC 
    and the idea is we substact the % of the ATM light so to substract it from 1 
    and find the transmission - we find the % of the atmospheric light and remove it
    from the whole
    ''' 
    transmission = 1 - omega * DarkChannel(normI)
    return transmission

# BOX FILTER - for every pixel calculate the average in its neighbourhood

'''
Covariance tells us the relation between two variables - do they change
together in one direction if covariance > 0 than they are positively related 
otherwise - if one changes and the other one not - covariance is close to zero
Cov(x, y) = E[(X - E[X])(Y - E[Y])] = E[XY] - E[X] - E[Y]
Variance(x) = Cov(x, x) - it tells us the deviation of the x from its average
- we want to see the change of tha transmission ratio to the real image
- we can represent them with linear regression - tr = a.I + b
so a is cov(I,tr)/(var(I,I) + eps) -> we want to see how tr changes relative to the real image
'''
def findRatio(im, tr, r):

    mean_I = cv2.boxFilter(im, cv2.CV_64F, (r, r))
    mean_tr = cv2.boxFilter(tr, cv2.CV_64F, (r, r))

    mean_Itr = cv2.boxFilter(im*tr, cv2.CV_64F, (r, r))
    mean_II = cv2.boxFilter(im*im, cv2.CV_64F, (r, r))

    cov = mean_Itr - mean_I*mean_tr
    var = mean_II - mean_I*mean_I

    # we present the relativity of the real image to the transmission with linear equation tr = a*I + b
    eps = 1e-9
    a = cov/(var + eps)
    # we want to find the dependency between image and transmission - using covariance and variance
    # so to preserve the textures even though they have been fogged -> if we find the relation we will know
    # which textures intersect in both real fogged image and the transmission one
    # here we calculate the means, because we get want to detect the whitest regions and we apply box filter to the
    b = mean_tr - a*mean_I # we want the relation from the whole window not pixel per pixel so that's why we get to multiply with the means 
    # we average a and b - each pixel is part of many overlapping regions and we get the informaton from all regions
    
    mean_a = cv2.boxFilter(a, cv2.CV_64F, (r, r))
    mean_b = cv2.boxFilter(b, cv2.CV_64F, (r, r))

    '''
    Here we get the average of a and b, because pixels in the sliding windows overlap, so
    we won't know whether to get a1.pixelij from the first sliding window or a2.pixelij from 
    the second and so on -> so we can combine all the results, sum it and find its average
    so because of the sliding window -> for each pixel we will have different aij values,calculated
    from each sliding window, we find a = mean(sum of all aijs from the different sliding windows)

    The idea is to smooth the trasmission to match the textures
    Covariance tells us how X and Y change together, but variance tells us how X varies on its own
    and Cov(x,y) / var(x) -> gives us the ratio of change of X relative to Y
    '''

    final = mean_a*im + mean_b
    return final

def findJ(im, A, tr):
    # I = J.t + A(1-t) -> J = (I - A + At) / t = (I - A)/t + A
    # also we need to expand the the dimensions of I -> 2D to 3D - cause im is in 3D shape
    J = (im - A) / tr[:, :, np.newaxis] + A
    return J

def Defogger(image):
    im = image / 255.0
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) / 255.0

    A = find_Atm_light(im)
    tr = transmission(im, 0.95)
    t = findRatio(g, tr, 80)

    t0 = 0.1
    tr = cv2.max(t, t0) # get the max, because if tr is too small then we J will become too big - we are getting close to division by zero
    result = findJ(im, A, tr)
    result = result.clip(0., 1.) # clip normalize the values between 0 and 1
    result = (result * 255).astype(int)
    return result

im = plt.imread("/home/users/mms00747/Downloads/fogi.jpeg")[:, :, :3]


# plt.imshow(im)
# plt.show()

# # Defogger(im)
# plt.imshow(Defogger(im))
# plt.show()
# plt.imshow(Dehaze(im))
# plt.show()

