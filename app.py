import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError


def read_photo(upload):
    with Image.open(upload) as original:
        photo = ImageOps.exif_transpose(original).convert("RGB")
        photo.thumbnail((1600, 1600))
        return np.asarray(photo)


def stitch(left, right):
    sift = cv2.SIFT_create()
    left_points, left_desc = sift.detectAndCompute(cv2.cvtColor(left, cv2.COLOR_RGB2GRAY), None)
    right_points, right_desc = sift.detectAndCompute(cv2.cvtColor(right, cv2.COLOR_RGB2GRAY), None)
    failure = "Choisis deux photos nettes qui montrent une partie commune de la scène."
    if left_desc is None or right_desc is None or len(left_desc) < 2:
        raise ValueError(failure)

    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(right_desc, left_desc, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    if len(matches) < 8:
        raise ValueError(failure)
    source = np.float32([right_points[match.queryIdx].pt for match in matches])
    target = np.float32([left_points[match.trainIdx].pt for match in matches])
    transform, inliers = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
    if transform is None or inliers is None or inliers.sum() < 8:
        raise ValueError(failure)

    lh, lw = left.shape[:2]
    rh, rw = right.shape[:2]
    corners = np.float32([[[0, 0], [rw, 0], [rw, rh], [0, rh]]])
    projected = cv2.perspectiveTransform(corners, transform)[0]
    if not np.isfinite(projected).all() or not cv2.isContourConvex(projected):
        raise ValueError(failure)
    x0, y0 = np.floor(np.minimum(projected.min(axis=0), 0))
    x1, y1 = np.ceil(np.maximum(projected.max(axis=0), [lw, lh]))
    if x1 - x0 > 4500 or y1 - y0 > 4500 or (x1 - x0) * (y1 - y0) > 8_000_000:
        raise ValueError(failure)
    size = (int(x1 - x0), int(y1 - y0))
    translation = np.float64([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]])
    offset_x, offset_y = int(-x0), int(-y0)

    warped = cv2.warpPerspective(right, translation @ transform, size)
    right_mask = cv2.warpPerspective(
        np.ones((rh, rw), np.uint8), translation @ transform, size, flags=cv2.INTER_NEAREST
    )
    left_mask = np.zeros(size[::-1], np.uint8)
    region = np.s_[offset_y:offset_y + lh, offset_x:offset_x + lw]
    left_mask[region] = 1

    # Give each image more weight away from its edges.
    left_distance, right_distance = (
        cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        for mask in (left_mask, right_mask)
    )
    weight = left_distance[region] / (left_distance[region] + right_distance[region])
    warped[region] = np.rint(
        left * weight[..., None] + warped[region] * (1 - weight[..., None])
    ).astype(np.uint8)
    return warped, int(inliers.sum())


@st.cache_data(show_spinner=False, max_entries=2)
def build_png(left, right):
    panorama, count = stitch(left, right)
    success, encoded = cv2.imencode(".png", cv2.cvtColor(panorama, cv2.COLOR_RGB2BGR))
    if not success:
        raise ValueError("Impossible de préparer le PNG.")
    return encoded.tobytes(), count


def main():
    st.set_page_config(page_title="PanoSIFT", layout="wide")
    st.title("PanoSIFT")
    st.write("Assemble deux photos d’une même scène pour créer un panorama.")
    photos = []
    for label, column in zip(("Photo de gauche", "Photo de droite"), st.columns(2)):
        with column:
            upload = st.file_uploader(label, type=["jpg", "jpeg", "png"])
            if upload is None:
                continue
            try:
                photo = read_photo(upload)
            except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
                st.error("Cette photo est illisible.")
                continue
            photos.append(photo)
            st.image(photo)

    if st.button("Créer le panorama", type="primary", disabled=len(photos) != 2):
        try:
            with st.spinner("Assemblage des photos…"):
                png, count = build_png(*photos)
        except (ValueError, cv2.error) as error:
            st.error(str(error))
            return
        st.image(png, caption=f"Panorama aligné à partir de {count} correspondances SIFT.")
        st.download_button("Télécharger le PNG", png, "panosift.png", "image/png", on_click="ignore")


if __name__ == "__main__":
    main()
