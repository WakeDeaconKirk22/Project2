import cv2
import numpy as np

data = np.load('calibration_data.npz')
print("keys:", data.files)
mtx = data['camera_matrix']
dist = data['dist_coeffs']

print("Camera Matrix:\n", mtx)
print("Distortion Coefficients:\n", dist)




chessBoardSize = (8, 6)
squareSize = 1.0 # in mm


objp = np.zeros((chessBoardSize[0]*chessBoardSize[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessBoardSize[0], 0:chessBoardSize[1]].T.reshape(-1, 2)
objp *= squareSize


cube_size = squareSize
cube_points = np.float32([
    [0, 0, 0], [0, cube_size, 0], [cube_size, cube_size, 0], [cube_size, 0, 0],
    [0, 0, -cube_size], [0, cube_size, -cube_size], [cube_size, cube_size, -cube_size], [cube_size, 0, -cube_size]
])

def draw_cube(img, corners, imgpts):
    imgpts = np.int32(imgpts).reshape(-1, 2)

    img = cv2.drawContours(img, [imgpts[:4]], -1, (0, 255, 0), -3)

    for i, j in zip(range(4), range(4, 8)):
        img = cv2.line(img, tuple(imgpts[i]), tuple(imgpts[j]), (255, 0, 0), 3)

    img = cv2.drawContours(img, [imgpts[4:]], -1, (0, 0, 255), 3)

    return img

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, chessBoardSize, None)

    if found:  
        cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), 
                         criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        cv2.drawChessboardCorners(frame, chessBoardSize, corners, found)

        ret, rvecs, tvecs = cv2.solvePnP(objp, corners, mtx, dist)

        imgpts, _ = cv2.projectPoints(cube_points, rvecs, tvecs, mtx, dist)
        frame = draw_cube(frame, corners, imgpts)

        cv2.putText(frame,f"rvecs: {np.round(rvecs.ravel(),2)}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,(0,0,255),2)
        cv2.putText(frame,f"tvecs: {np.round(tvecs.ravel(),2)}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.6,(0,0,255),2)

    cv2.imshow('frame', frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
