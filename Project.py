"""Image stitching project.

Part 1: Harris-style corner detection, non-maximal suppression, SIFT-like
        descriptors and ratio-test matching (written from scratch).
Part 2: Homography estimation with RANSAC and panorama stitching.
"""

import random

import cv2
import numpy as np

random.seed(1)

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
CORNER_RESPONSE_THRESHOLD = 23000   # minimum corner response kept by detectCorner
NMS_THRESHOLD = 35000               # minimum local maximum kept by nonmaxSuppression
NMS_SUPPRESSION_FACTOR = 0.8        # neighbour must be this much stronger to suppress
MAX_RADIUS = 10000000               # radius used when no stronger neighbour exists
MAX_DISPLAY_FEATURES = 300          # number of keypoints drawn in the output images
MATCH_RATIO_THRESHOLD = 0.8         # ratio-test threshold for descriptor matching
RANSAC_ITERATIONS = 100


# --------------------------------------------------------------------------
# Corner detection and feature description
# --------------------------------------------------------------------------
def detectCorner(name):
    """Compute the thresholded corner response, gradient angle and magnitude."""
    image = cv2.imread(name)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    rows = image.shape[0]
    cols = image.shape[1]

    # Image gradients
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    # Smoothed products of gradients
    Ixx = cv2.GaussianBlur(dx * dx, (3, 3), 0, borderType=cv2.BORDER_DEFAULT)
    Ixy = cv2.GaussianBlur(dx * dy, (3, 3), 0, borderType=cv2.BORDER_DEFAULT)
    Iyy = cv2.GaussianBlur(dy * dy, (3, 3), 0, borderType=cv2.BORDER_DEFAULT)

    angle = np.arctan2(dy, dx) * 180 / np.pi
    magnitude = np.sqrt((dx ** 2) + (dy ** 2))

    # Corner response: det(M) / trace(M)
    trace = Ixx + Iyy + 1e-8
    det = Ixx * Iyy - Ixy * Ixy
    r = det / trace

    # Keep only strong responses
    corners = np.zeros_like(gray, dtype=np.float32)
    for y in range(rows):
        for x in range(cols):
            if r[y, x] > CORNER_RESPONSE_THRESHOLD:
                corners[y, x] = r[y, x]

    return corners, angle, magnitude


def nonmaxSuppression(c, angle, image):
    """Find local maxima of the corner response and rank them by suppression radius.

    Returns the keypoints (largest suppression radius first) and the
    non-max-suppressed response map.
    """
    offset = 1
    features = []
    nonMax = np.zeros_like(c, dtype=np.float32)

    # Collect keypoints at strong local maxima of every 3x3 neighbourhood
    for y in range(offset, c.shape[0] - offset):
        for x in range(offset, c.shape[1] - offset):
            neighbourhood = c[y - offset:y - offset + 3, x - offset:x - offset + 3]
            _, max_val, _, max_loc = cv2.minMaxLoc(neighbourhood)

            if max_val > NMS_THRESHOLD:
                suppressed = np.zeros((3, 3), dtype=np.float32)
                suppressed[max_loc[1], max_loc[0]] = max_val
                nonMax[y - offset:y - offset + 3, x - offset:x - offset + 3] = suppressed

                keypoint = cv2.KeyPoint()
                keypoint.angle = angle[y, x]
                keypoint.size = 10
                keypoint.response = c[y, x]
                keypoint.pt = (x, y)
                features.append(keypoint)

    print("Features:", len(features))

    # For each keypoint, find the distance to the nearest significantly stronger one
    features_with_radius = []
    for point in features:
        min_radius = -1
        mx, my = point.pt
        mx, my = int(mx), int(my)

        for other in features:
            rx, ry = other.pt
            rx, ry = int(rx), int(ry)

            if point.pt != other.pt:
                if c[my, mx] < NMS_SUPPRESSION_FACTOR * c[ry, rx]:
                    distance = float(np.sqrt((mx - rx) ** 2 + (my - ry) ** 2))

                    if min_radius == -1:
                        min_radius = distance

                    if distance < min_radius:
                        min_radius = distance

        if min_radius == -1:
            min_radius = MAX_RADIUS

        features_with_radius.append((point, min_radius))

    # Largest radius first, so the most "isolated" corners rank highest
    features_with_radius.sort(key=lambda item: item[1], reverse=True)
    best_features = [feature for feature, _ in features_with_radius]

    cv2.waitKey(0)
    return best_features, nonMax


def featureDescriptor(features, image, angle, magnitude):
    """Build a 128-value descriptor (4x4 cells x 8 bins) for each valid keypoint."""
    descriptors = []
    cols = image.shape[1]
    rows = image.shape[0]

    for feature in features:
        x = int(feature.pt[0])
        y = int(feature.pt[1])

        # Skip keypoints too close to the border for a 16x16 window
        if (x - 8) >= 0 and x + 8 <= cols and (y - 8) >= 0 and y + 8 <= rows:
            window_magnitude = magnitude[y - 8:y + 8, x - 8:x + 8]
            window_angle = angle[y - 8:y + 8, x - 8:x + 8]

            # Rotate angles relative to the dominant orientation
            rotated_angle = angleInv(window_angle)
            norm_mag = cv2.normalize(window_magnitude, None, alpha=0, beta=1,
                                     norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)

            descriptor = []
            for i in range(0, 16, 4):
                for j in range(0, 16, 4):
                    cell_mag = norm_mag[i:i + 4, j:j + 4]
                    cell_ang = rotated_angle[i:i + 4, j:j + 4]
                    for value in calhistogram(cell_mag, cell_ang):
                        descriptor.append(value)

            descriptors.append(descriptor)

    return np.asarray(descriptors)


def findMatches(descriptor1, descriptor2):
    """Match descriptors using the ratio of best to second-best SSD."""
    matches = []
    ssd = []

    for index1, point1 in enumerate(descriptor1):
        sum_of_square = np.sum((descriptor2 - point1) ** 2, axis=1)

        best_index = np.argmin(sum_of_square)
        best_value = sum_of_square[best_index]

        remaining = np.delete(sum_of_square.copy(), best_index)
        second_value = remaining[np.argmin(remaining)]

        ratio = float(best_value / second_value)

        if ratio < MATCH_RATIO_THRESHOLD:
            matches.append(cv2.DMatch(index1, best_index, ratio))
            ssd.append(ratio)

    matches = sorted(matches, key=lambda match: match.distance)
    return matches, ssd


def Sort(list_):
    """Sort (item, value) pairs by value, largest first (in place)."""
    list_.sort(key=lambda item: item[1], reverse=True)
    return list_


def angleInv(angle_):
    """Subtract the dominant orientation (10-degree bins) from every angle."""
    rotated = angle_.copy()

    # Histogram of orientations
    histogram = np.zeros(36, dtype=int)
    for y in range(angle_.shape[0]):
        for x in range(angle_.shape[1]):
            degrees = rotated[y, x]
            if degrees < 0:
                degrees = degrees + 360

            index = int(degrees / 10)
            histogram[index] = histogram[index] + 1

    dominant_bin = np.argmax(histogram)

    # Rotate all angles by the dominant orientation
    for y in range(angle_.shape[0]):
        for x in range(angle_.shape[1]):
            rotated[y, x] = rotated[y, x] - (dominant_bin * 10)

    return rotated


def calhistogram(mag, ang):
    """8-bin (45-degree) magnitude-weighted orientation histogram, normalised and clipped at 0.2."""
    hist = np.zeros(8, dtype=np.float32)

    for y in range(ang.shape[0]):
        for x in range(ang.shape[1]):
            a = ang[y, x]
            if a < 0:
                a = a + 360

            bin_index = int(a / 45)
            hist[bin_index] = hist[bin_index] + mag[y, x]

    hist = cv2.normalize(hist, None, alpha=0, beta=1,
                         norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    for i in range(8):
        if hist[i] > 0.2:
            hist[i] = 0.2

    return hist


# --------------------------------------------------------------------------
# Homography estimation and stitching
# --------------------------------------------------------------------------
def project(x1, y1, H1):
    """Project the point (x1, y1) through homography H1."""
    denominator = H1[2, 0] * x1 + H1[2, 1] * y1 + H1[2, 2]

    px2 = (H1[0, 0] * x1 + H1[0, 1] * y1 + H1[0, 2]) / denominator
    py2 = (H1[1, 0] * x1 + H1[1, 1] * y1 + H1[1, 2]) / denominator

    return px2, py2


def computeInlierCount(H, matches_, keypoint1, keypoint2, inlierThreshold=50):
    """Count matches whose projected point lands within inlierThreshold pixels."""
    inlier_count = 0

    for match in matches_:
        x1, y1 = np.float32(keypoint1[match.queryIdx].pt)
        x2, y2 = np.float32(keypoint2[match.trainIdx].pt)

        proj_x, proj_y = project(x1, y1, H)
        distance = np.sqrt((proj_x - x2) ** 2 + (proj_y - y2) ** 2)

        if distance < inlierThreshold:
            inlier_count = inlier_count + 1

    return inlier_count


def computeInliers(H, matches_, keypoint1, keypoint2, inlierThreshold=20):
    """Return the matches whose projected point lands within inlierThreshold pixels."""
    inliers = []

    for match in matches_:
        x1, y1 = np.float32(keypoint1[match.queryIdx].pt)
        x2, y2 = np.float32(keypoint2[match.trainIdx].pt)

        proj_x, proj_y = project(x1, y1, H)
        distance = np.sqrt((proj_x - x2) ** 2 + (proj_y - y2) ** 2)

        if distance < inlierThreshold:
            inliers.append(match)

    return np.asarray(inliers)


def RANSAC(matches, numIterations, keypoint1, keypoint2):
    """Estimate a homography with RANSAC.

    Returns the final inliers, the homography refit on those inliers,
    and its inverse.
    """
    best_inlier_count = 0

    for _ in range(numIterations):
        random_matches = random.sample(matches, k=4)

        src = np.float32([keypoint1[m.queryIdx].pt for m in random_matches])
        dest = np.float32([keypoint2[m.trainIdx].pt for m in random_matches])

        candidate_H, _ = cv2.findHomography(src, dest, 0)
        inlier_count = computeInlierCount(candidate_H, matches, keypoint1, keypoint2)

        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_H = candidate_H

    final_inliers = computeInliers(best_H, matches, keypoint1, keypoint2)

    final_H, _ = cv2.findHomography(
        np.float32([keypoint1[m.queryIdx].pt for m in final_inliers]),
        np.float32([keypoint2[m.trainIdx].pt for m in final_inliers]),
        0,
    )

    return final_inliers, final_H, np.linalg.inv(final_H)


def stitch(image1, image2, H, HomInv):
    """Warp image2 into image1's frame and overlay image1 on the result."""
    # Corners of image2 as (x, y)
    top_left = (0, 0)
    bottom_left = (0, image2.shape[0])
    top_right = (image2.shape[1], 0)
    bottom_right = (image2.shape[1], image2.shape[0])
    corners = np.array([[top_left],
                        [bottom_left],
                        [top_right],
                        [bottom_right]])

    # Corners of image1 as (x, y)
    image1_corners = np.array([[0, 0],
                               [0, image1.shape[0]],
                               [image1.shape[1], image1.shape[0]],
                               [image1.shape[1], 0]])

    # Where image2's corners land in image1's frame
    stitched_corners = np.array(
        [project(corner[:, 0], corner[:, 1], HomInv) for corner in corners],
        dtype=np.int32,
    ).reshape(-1, 2)

    # Bounding box of the combined canvas
    minx = np.minimum(np.min(image1_corners[:, 0]), np.min(stitched_corners[:, 0]))
    miny = np.minimum(np.min(image1_corners[:, 1]), np.min(stitched_corners[:, 1]))
    maxx = np.maximum(np.max(image1_corners[:, 0]), np.max(stitched_corners[:, 0]))
    maxy = np.maximum(np.max(image1_corners[:, 1]), np.max(stitched_corners[:, 1]))

    # Translate so the canvas starts at (0, 0), then warp image2
    translation = np.array([[1, 0, -minx],
                            [0, 1, -miny],
                            [0, 0, 1]])
    warp_matrix = np.dot(translation, HomInv)
    canvas_width = maxx - minx
    canvas_height = maxy - miny

    stitched = cv2.warpPerspective(image2, warp_matrix, (canvas_width, canvas_height))

    # Paste image1 wherever the warped image has an empty (black) channel
    for x, i in enumerate(range(-minx, -minx + image1.shape[1])):
        for y, j in enumerate(range(-miny, -miny + image1.shape[0])):
            stitched[j, i] = image1[y, x] if all(stitched[j, i]) == 0 else stitched[j, i]

    cv2.waitKey(0)
    return stitched


# --------------------------------------------------------------------------
# Pipelines
# --------------------------------------------------------------------------
def siftStitch(img1, img2):
    """Match two images with OpenCV SIFT + RANSAC and return the stitched result."""
    sift = cv2.xfeatures2d.SIFT_create()

    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda match: match.distance)

    _, hom, hom_inv = RANSAC(matches, RANSAC_ITERATIONS, kp1, kp2)
    return stitch(img1, img2, hom, hom_inv)


def drawTopKeypoints(image, keypoints):
    """Draw the strongest keypoints on a copy of the image."""
    return cv2.drawKeypoints(image, keypoints[:MAX_DISPLAY_FEATURES], None,
                             color=(0, 255, 0),
                             flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)


def main(first, second):
    """Stitch Rainier<first>.png and Rainier<second>.png into Rainier<first><second>.png.

    When first == 1, also runs the from-scratch feature pipeline and saves
    the intermediate result images.
    """
    name1 = "Rainier" + str(first) + ".png"
    img1 = cv2.imread(name1, cv2.COLOR_BGR2GRAY)
    name2 = "Rainier" + str(second) + ".png"
    img2 = cv2.imread(name2, cv2.COLOR_BGR2GRAY)

    finalimage = siftStitch(img1, img2)

    if first == 1:
        image_first = img1.copy()
        image_second = img2.copy()

        c1, angle1, magnitude1 = detectCorner(name1)
        c2, angle2, magnitude2 = detectCorner(name2)

        features1, _ = nonmaxSuppression(c1, angle1, image_first)
        features2, _ = nonmaxSuppression(c2, angle2, image_second)

        descriptor_1 = featureDescriptor(features1, image_first, angle1, magnitude1)
        descriptor_2 = featureDescriptor(features2, image_second, angle2, magnitude2)

        matches, _ = findMatches(descriptor_1, descriptor_2)
        matches_refined, _, _ = RANSAC(matches, RANSAC_ITERATIONS, features1, features2)

        all_matches_image = cv2.drawMatches(image_first, features1,
                                            image_second, features2, matches, None)
        refined_matches_image = cv2.drawMatches(image_first, features1,
                                                image_second, features2, matches_refined, None)

        cv2.imwrite("1b.png", drawTopKeypoints(img1, features1))
        cv2.imwrite("1c.png", drawTopKeypoints(img2, features2))
        cv2.imwrite("2.png", all_matches_image)
        cv2.imwrite("3.png", refined_matches_image)
        cv2.imwrite("4.png", finalimage)

    name = "Rainier" + str(first) + str(second) + ".png"
    cv2.imwrite(name, finalimage)
    cv2.waitKey(0)


def User_images(first, second):
    """Stitch userclicked<first>.png and userclicked<second>.png."""
    name = "userclicked" + str(first) + ".png"
    img1 = cv2.imread(name, cv2.COLOR_BGR2GRAY)
    name = "userclicked" + str(second) + ".png"
    img2 = cv2.imread(name, cv2.COLOR_BGR2GRAY)

    finalimage = siftStitch(img1, img2)

    name = "userclicked" + str(first) + str(second) + ".png"
    cv2.imwrite(name, finalimage)
    print("Done user Images")
    cv2.waitKey(0)


def Main_project():
    """Run corner detection on Boxes.png, then stitch the Rainier images in sequence."""
    boxes = cv2.imread("Boxes.png")
    corners, angle, _ = detectCorner("Boxes.png")
    boxes_features, _ = nonmaxSuppression(corners, angle, boxes)
    cv2.imwrite("1a.png", cv2.drawKeypoints(cv2.imread("Boxes.png"), boxes_features, None,
                                            color=(0, 255, 0),
                                            flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS))
    print("Boxes.png corner detected")

    main(1, 2)
    print("Stitched image 1 and 2")
    main(12, 3)
    print("Stitched Previous and 3")
    main(123, 4)
    print("Stitched Previous and 4")
    main(1234, 5)
    print("Stitched Previous and 5")
    main(12345, 6)
    print("Stitched Previous and 6")
    print("Stitched all images")


def User_project():
    """Stitch the user-provided images."""
    User_images(1, 2)
    User_images(12, 3)


if __name__ == "__main__":
    Main_project()
    User_project()