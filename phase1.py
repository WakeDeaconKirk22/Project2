import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
#Define chessboard 

chessboardSize = (8, 6)
save_path = './calibration_images/'

displayCheck = True
numImages = 1
squareSize = 1.0  # in meters

#prepare object 3d points  
os.makedirs(save_path, exist_ok=True)

# Start camera 
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Starting camera...")
print ("System will automatically save valid calibration images when pattern is detected.")
print("press 'q' to quit.")

count = 0

while count < numImages:
    ret, frame = cap.read()
    if not ret:
        continue
  
    
    cleanFrame  = frame.copy()


    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


    found, corners = cv2.findChessboardCorners(gray, chessboardSize, 
                                               cv2.CALIB_CB_ADAPTIVE_THRESH 
                                               + cv2.CALIB_CB_NORMALIZE_IMAGE 
                                               + cv2.CALIB_CB_FAST_CHECK)
    
   
  

    if found:

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)



        cv2.drawChessboardCorners(frame, chessboardSize, corners2, found)
        cv2.putText(frame, "Pattern found! Saving image... press 's' to save", (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

  
    else:
        cv2.putText(frame, "Pattern not found", (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
   
    cv2.imshow('Calibration', frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s') and found:
        img_name = os.path.join(save_path, f"calib_image_{count+1:02d}.png")
        cv2.imwrite(img_name, cleanFrame)
        print(f"Saved {img_name}")
        count += 1
    
    elif key == ord('q'):
        print("Quitting...")
        cap.release()
        cv2.destroyAllWindows()
        exit()
       

print(f"\n Capture session ended. {count} images saved in '{save_path}'")


#Calibration 


print("\nStarting calibration...")

objp = np.zeros((chessboardSize[0]*chessboardSize[1],3), np.float32)
objp[:,:2] = np.mgrid[0:chessboardSize[0],0:chessboardSize[1]].T.reshape(-1,2)
objp *= squareSize  # Set square size in your defined unit (e.g., millimeters)

objpoints = [] # 3d point in real world space
imgpoints = [] # 2d points in image plane.

save_path = './calibration_images/'

images = [os.path.join(save_path, f) for f in os.listdir(save_path) if f.endswith('.png')]
for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCorners(gray, chessboardSize, None)

    if found:
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1),
                                    criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        imgpoints.append(corners2)
print(f"Using {len(objpoints)} valid images for calibration.")

ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

print("\nCalibration complete.")
print("Reprojection error:", ret)
print("Camera matrix:\n", mtx)



#Validation
test_img = cv2.imread(images[0])


h, w = test_img.shape[:2]
newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w,h), 1, (w,h))

undistored = cv2.undistort(test_img, mtx, dist, None, newcameramtx)

combined = np.hstack((test_img, undistored))
cv2.imshow("Comparison (Left: Original, Right: Undistorted)", combined)


outpath_path = os.path.join(save_path,'validation_result.png')
cv2.imwrite(outpath_path, combined)

print(f"\nValidation result saved to '{outpath_path}'")

print("\nPress any key to exit.")

cv2.waitKey(0)
cv2.destroyAllWindows()

np.savez('calibration_data.npz', camera_matrix=mtx, dist_coeffs=dist, rvecs=rvecs, tvecs=tvecs)
print("\nCalibration data saved to 'calibration_data.npz'")



