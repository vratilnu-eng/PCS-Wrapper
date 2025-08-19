import psycopg2
import json
import math
import numpy as np
import requests
import os
import requests
from tqdm import tqdm
import sys
from PIL import Image,ImageDraw
from io import BytesIO
from baadal.storage.aws import AWS,FileType
from baadal.playment.utils import natural_sort
from dotenv import load_dotenv
sys.path.append("/home/shared/")
from pypcd import *
sys.path.append("/home/shared/user_module/")
from internal_functions import *
from tqdm import tqdm
import copy
import uuid
import pandas as pd
from copy import deepcopy
import time
import urllib
from multiprocessing import Pool
from tqdm import tqdm_notebook
import zlib
import numpy as np
import psycopg2
import urllib
import re
from io import BytesIO
import requests
import os
from copy import deepcopy
import json
from scipy.spatial import KDTree
from pyquaternion import Quaternion
from tqdm import tqdm
from dotenv import dotenv_values
import tempfile
import uuid
import time
import logging 
import pandas as pd
from baadal.storage.aws import AWS
import zlib
from collections import defaultdict
from multiprocessing import Pool, cpu_count
from sklearn.neighbors import KDTree
from datetime import datetime
from PIL import ImageColor
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import ast
import open3d as o3d


# new keys, Put by DV
load_dotenv('/home/shared/user_module/cred.env')
aws_access_key = os.environ.get('AWS_ACCESS_Soumya', '')
aws_secret = os.environ.get('AWS_SECRET_Soumya', '')

aws = AWS(access_key = aws_access_key, secret_key=aws_secret)
BUCKET = 'playment-fms-customer'



bearer = "Bearer eyJhbGciOiJIUzI1NiJ9.eyJpYXQiOjE3MjM0NjgxNDIsImlkIjoiNjUwMWU2NjEtOGYxYy00MjQ5LWE4MjctZDgxNzgxNWNiM2M3Iiwicm9sZXMiOlsiYWRtaW4iXSwicHdkX3VwZGF0ZWRfYXQiOjE2ODQ0ODYxNjQxNjd9.4Mcb2NzXaZUXLsCIl2t-nsPPketI6tEiX-MGCiVuzxo"

BEARER_TOKEN = bearer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

annot_segment3d_structure = {
    '_id': '',
    'text': '',
    'type': 'segmentation3d',
    'color': '',
    'label': '',
    'class_id': '',
    'frame_id': '',
    'track_id': '',
    'label_key': '',
    'sensor_id': 'lidar',
    '_isStationary': False,
}

MASK = {
        '_id':'',
        'url':None,
        'type':'segmentation3d',
        'frame_id':'',
        'label_url':'',
        'sensor_id': ''
        }

track_structure = {
    '_id': '',
    'type': 'segmentation3d',
    'color': '',
    'label': '',
    'state': 'editable',
}    
    
def log_timing(start_time, label="Operation"):
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    logging.info(f"{label} completed at {end_time}, Duration: {duration:.4f} seconds")
    
def calc_dist(point):
    return np.sqrt((point**2).sum())

def get_mask_labels_array(luigi_url, o3d):
    start_time = datetime.now()
    logger.info("Starting mask label download and parsing.")

    try:
        url_new = "https://luigi.playment.io/api/v1/attachments?url=" + luigi_url
        logger.info(f"Fetching mask labels from URL: {url_new}")

        res = requests.get(url_new, headers={"Authorization": BEARER_TOKEN}, timeout=10)
        res.raise_for_status()

        logger.info("Request successful, decoding content.")
        decoded_data = res.content.decode('UTF-8')
        logger.debug(f"Decoded data (first 100 chars): {decoded_data[:100]}...")

        arr = np.array(ast.literal_eval(decoded_data), dtype=np.uint32)
        logger.info("Array successfully created from decoded data.")

        return arr

    except requests.exceptions.RequestException as e:
        logger.error(f"Request failed: {e}")
        raise

    except Exception as e:
        logger.error(f"Error processing data: {e}")
        raise
        
def find_header_end_index(point_cloud_data):
    logger.info("Starting search for header end index.")

    header_end_index = 0
    try:
        while not point_cloud_data[header_end_index].strip().lower().startswith('data'):
            logger.debug(f"Line {header_end_index}: {point_cloud_data[header_end_index].strip()}")
            header_end_index += 1

        logger.info(f"'data' line found at index {header_end_index}.")
        return header_end_index

    except IndexError:
        logger.error("'data' line not found in point cloud header.")
        raise ValueError("'data' line not found in point cloud header.")
        
def get_points(luigi_url, o3d):

    api_base_url = "https://luigi.playment.io/api/v1/attachments?url=" + luigi_url
    logger.info(f" Fetching api_base_url from luigi url :{api_base_url}")
    response = requests.get(api_base_url, headers = {"Authorization": BEARER_TOKEN})
    try :
        if '.pcd' in luigi_url:

            logger.info(f"Detected .pcd file in URL: {luigi_url}")
            with tempfile.NamedTemporaryFile(suffix='.pcd', delete=True) as tmpfile:
                tmpfile.write(response.content)
                frame_pcd = o3d.t.io.read_point_cloud(tmpfile.name)
            logger.info("Successfully read .pcd file.")
            return frame_pcd.point.positions.numpy()

        else:
            logger.info("Non-.pcd file detected. Starting decompression.")
            decompressed_data = zlib.decompress(response.content)
            pcd_data = decompressed_data.decode('UTF-8').splitlines()
            logger.debug("Decompression completed")
            header_end_index = find_header_end_index(pcd_data)
            points_start_index = header_end_index + 1
            points = [list(map(lambda e: float(e), point.strip().split(' '))) for point in pcd_data[points_start_index:]]
            points_array = np.asarray(points)
            logger.info("Successfully parsed point data.")
            return points_array
        
    except requests.exceptions.RequestException as e:
        logger.error(f"Request failed while processing {luigi_url}: {e}")
        raise

    except Exception as e:
        logger.error(f"Unexpected error while processing {luigi_url}: {e}")
        raise
        
def convert_to_luigi_url(source_url, url_type, store_path):
    api_url_base = "https://luigi.playment.io/api/v1/validate-attachments"
    logger.info("started to fetch the url ")
    headers = {
        "Content-Type": "application/json",
        "Authorization": BEARER_TOKEN
    }
    payload = {
        "urls": [{
            "url": source_url,
            "type": url_type
        }],
       "store_path": store_path
    }

    response = requests.post(api_url_base, headers=headers, json=payload)
    logger.info('Successfully converted to Luigi Url')
    return response.json()['data'][source_url]['playment_url']

def get_client_id(f_id):
    query="""
    select client_id from projects
    where id='{}'
    """.format(f_id)
    results = exec_query_replica(query)
    return results[0][0]

def pose_to_tm(pose):
    q_w, q_x, q_y, q_z, x, y, z = pose['heading']['w'], pose['heading']['x'], pose['heading']['y'],                   pose['heading']['z'],pose['position']['x'],pose['position']['y'], pose['position']['z']
    logger.info('Started the process')
    tm = Quaternion(w=q_w, x=q_x, y=q_y, z=q_z).transformation_matrix
    tm[0][3] = x
    tm[1][3] = y
    tm[2][3] = z
    logger.info('Successfully converted pose to tm')
    return tm

def get_lidar_sensor_id(sensor_meta:dict) -> str:
    """
    get_lidar_sensor_id finds and gives the sensor id of lidar sensor from the sensor meta data

    :param sensor_meta: Sensor meta as present in the sensor data of the build of sensor fusion base type jobs
    :return: Sensor id of the lidar sensor_id
    """
    logger.info("Looking for lidar sensor in sensor metadata.")
    lidar_sensor_id = None
    for sensor_meta_entry in sensor_meta:
        if sensor_meta_entry['modality'] == 'lidar':
            logger.info(f"Lidar sensor found: ID = {sensor_meta_entry['id']}")
            assert lidar_sensor_id is None, "Multiple lidar sensors present in sensor meta !"
            lidar_sensor_id = sensor_meta_entry['id']
    assert lidar_sensor_id is not None, "No lidar sensor found in sensor meta !"
    logger.info(f'Returning lidar sensor ID: {lidar_sensor_id}')
    return lidar_sensor_id

def get_downsampled_elements(elements, numElems):
    start_time = datetime.now()
    logging.info("Starting downsampling operation")

    try:
        array = np.array(elements)

        if len(array) == 0:
            raise ValueError("Input elements list is empty")
        out = array[np.round(np.linspace(0, len(array) - 1, numElems)).astype(int)]
        selected_elements = list(out)

        logging.info(f"Successfully downsampled {len(elements)} elements to {numElems}")
        log_timing(start_time, label="Downsampling")
        return selected_elements

    except Exception as e:
        logging.error(f"Failed to downsample elements: {e}")
        log_timing(start_time, label="Downsampling (error)")
        return []





def get_agg_keyframe(build):
    '''
    Returns frame-wise points and labels (all set to 0) in a dict.
    '''
    logger.info("Starting to extract aggregated keyframe data.")
    
    lidar_sensor_id = get_lidar_sensor_id(build['sensor_data']['sensor_meta'])
    logger.info(f"Using lidar sensor ID: {lidar_sensor_id}")
    
    frames = build['sensor_data']['frames']
    pcd_urls = []

    for f in frames:
        frame_id = f.get('frame_id')
        sensors = f.get('sensors', [])
        for s in sensors:
            if s.get('sensor_id') == lidar_sensor_id:
                url = s.get('data_url')
                pcd_urls.append((frame_id, url))
                logger.debug(f"Found point cloud for frame {frame_id}: {url}")

    combined_points = defaultdict(dict)
    
    for frame_id, url in pcd_urls:
        logger.info(f"Processing frame {frame_id}")
        download_pcd(url, 'temp.pcd')
        logger.debug("Downloaded .pcd file.")

        pc = PointCloud.from_path('temp.pcd') 
        logger.debug("Loaded point cloud data.")

        label = [0] * pc.pc_data.shape[0]
        points = np.hstack((
            pc.pc_data['x'].reshape(-1, 1),
            pc.pc_data['y'].reshape(-1, 1),
            pc.pc_data['z'].reshape(-1, 1)
        ))

        logger.debug(f"Created label and points array for frame {frame_id} (points: {points.shape[0]})")

        combined_points[frame_id]['label'] = label
        combined_points[frame_id]['points'] = points

    logger.info("Finished aggregating keyframe data.")
    return combined_points


def get_ground_data(pcd_urls, url_type, num_sectors, num_rings):
    ''' 
    Sends a request to segment point clouds and retrieve ground data.
    
    Input:
        - pcd_urls: List of point cloud URLs.
        - url_type: Either 'luigi' or 'public_url'.
        - num_sectors: Number of sectors to divide each PCD.
        - num_rings: Number of rings to divide each zone.
        
    Output:
        - Parsed ground label data.
    '''
    logger.info("Preparing request for ground segmentation.")
    
    headers = {
        'Authorization': bearer,
        'Content-Type': 'application/json'
    }
    
    payload = {
        'pcd_urls': pcd_urls,
        'url_type': url_type,
        'num_sectors_per_frame': num_sectors,
        'num_rings_each_zone': num_rings
    }

    base_url = "https://terra.ml.playment.io/segment-pcd"
    
    try:
        logger.debug(f"Sending POST request to {base_url} with payload: {payload}")
        response = requests.post(url=base_url, headers=headers, json=payload)
        logger.info(f"Received response with status code: {response.status_code}")
        
        if response.status_code >= 500:
            logger.error("Server-side error occurred.")
            raise Exception(response.text)
        
        if 400 <= response.status_code < 500:
            logger.error("Client-side error occurred.")
            raise Exception(response.text)
        
        output = response.json()['data']['ground_labels']
        logger.info("Successfully received ground labels.")
        return output

    except requests.exceptions.RequestException as e:
        logger.error(f"Request failed: {e}")
        raise

    except Exception as e:
        logger.error(f"Error processing ground data request: {e}")
        raise


def quaternion_to_euler(w, x, y, z):
    try :
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(t0, t1)
        logger.debug(f"Intermediate roll terms: t0={t0}, t1={t1}, roll={roll}")
        t2 = +2.0 * (w * y - z * x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch = math.asin(t2)
        logger.debug(f"Intermediate pitch terms: t2={t2} (clamped to {t2_clamped}), pitch={pitch}")
        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(t3, t4)
        logger.debug(f"Intermediate yaw terms: t3={t3}, t4={t4}, yaw={yaw}")
        logger.info('Successfully converted quaternion to euler')
        return (roll, pitch, yaw)
    except Exception as e:
        logger.error(f"Error converting to euler: {e}")
        raise
    


def euler_to_quaternion(roll, pitch, yaw):
    try :
        qx = np.sin(roll/2) * np.cos(pitch/2) * np.cos(yaw/2) - np.cos(roll/2) * np.sin(pitch/2) * np.sin(yaw/2)
        qy = np.cos(roll/2) * np.sin(pitch/2) * np.cos(yaw/2) + np.sin(roll/2) * np.cos(pitch/2) * np.sin(yaw/2)
        qz = np.cos(roll/2) * np.cos(pitch/2) * np.sin(yaw/2) - np.sin(roll/2) * np.sin(pitch/2) * np.cos(yaw/2)
        qw = np.cos(roll/2) * np.cos(pitch/2) * np.cos(yaw/2) + np.sin(roll/2) * np.sin(pitch/2) * np.sin(yaw/2)
        logger.debug(f'The euler values:qx={qx},qy={qy},qz={qz},qw={qw}')
        logger.info('Successfully converted euler to quaternion')
        return (qw, qx, qy, qz)
    except Exception as e:
        logger.error(f"Error converting to quaternion: {e}")
        raise



def annot_to_tm(annot):
    """
    Converts an annotation's quaternion rotation and center position
    into a 4x4 transformation matrix.

    :param annot: dict containing 'rotation' and 'center'
    :return: 4x4 transformation matrix (numpy array)
    """
    logger.info("Converting annotation to transformation matrix.")

    try:
        # Extract quaternion and position
        q_w = annot['rotation']['_w']
        q_x = annot['rotation']['_x']
        q_y = annot['rotation']['_y']
        q_z = annot['rotation']['_z']
        x = annot['center']['x']
        y = annot['center']['y']
        z = annot['center']['z']

        logger.debug(f"Quaternion: w={q_w}, x={q_x}, y={q_y}, z={q_z}")
        logger.debug(f"Translation: x={x}, y={y}, z={z}")

        # Create transformation matrix from quaternion
        tm = Quaternion(w=q_w, x=q_x, y=q_y, z=q_z).transformation_matrix
        logger.debug(f"Initial transformation matrix:\n{tm}")

        # Apply translation
        tm[0][3] = x
        tm[1][3] = y
        tm[2][3] = z
        logger.info("Transformation matrix successfully created.")
        logger.debug(f"Final transformation matrix:\n{tm}")

        return tm

    except KeyError as e:
        logger.error(f"Missing key in annotation: {e}")
        raise

    except Exception as e:
        logger.error(f"Error converting annotation: {e}")
        raise
        
def get_downsampled_annotated_pcd(build):
    '''
    Returns points and labels of the annotated downsampled PCD job in an array.
    '''
    try:
        total_start = datetime.now()
        logger.info("Starting get_downsampled_annotated_pcd.")

        start = datetime.now()
        lidar_sensor_id = get_lidar_sensor_id(build['sensor_data']['sensor_meta'])
        log_timing(start, "Get LiDAR sensor ID")

        fid = None
        pcd_url = None

        start = datetime.now()
        for idx, frame in enumerate(build['sensor_data']['frames']):
            if idx == 0:  # only first frame
                for sensor in frame['sensors']:
                    if sensor['sensor_id'] == lidar_sensor_id:
                        pcd_url = sensor['data_url']
                        fid = frame['frame_id']
                        logger.info(f"Found PCD URL: {pcd_url}, Frame ID: {fid}")
                        break
        if not pcd_url or not fid:
            logger.error("Failed to find PCD URL or Frame ID.")
            return None
        log_timing(start, "Find first frame and PCD URL")

        start = datetime.now()
        mask_url = None
        for mask in build['maker_response']['sensor_fusion_v2']['data']['masks']:
            if mask['frame_id'] == fid:
                mask_url = mask['label_url']
                logger.info(f"Found Mask URL: {mask_url}")
                break
        if not mask_url:
            logger.error("Failed to find Mask URL.")
            return None
        log_timing(start, "Find mask URL")

        start = datetime.now()
        download_pcd(pcd_url, 'pcd.pcd')
        download_pcd(mask_url, 'mask.txt')
        log_timing(start, "Download PCD and mask files")

        start = datetime.now()
        pc = PointCloud.from_path('pcd.pcd')
        log_timing(start, "Load PointCloud from file")

        start = datetime.now()
        with open("mask.txt", 'r') as f:
            label_keys = f.read()
        label_keys = np.array(eval(label_keys)).reshape(-1, 1)
        log_timing(start, "Read and parse mask labels")

        start = datetime.now()
        pcd = np.hstack((
            pc.pc_data['x'].reshape(-1, 1),
            pc.pc_data['y'].reshape(-1, 1),
            pc.pc_data['z'].reshape(-1, 1),
            label_keys
        ))
        log_timing(start, "Combine point cloud and labels")

        log_timing(total_start, "Total get_downsampled_annotated_pcd")
        return pcd

    except Exception as e:
        logger.exception("Exception occurred while processing the annotated point cloud.")
        return None
        
def propagate_to_agg_worker(args):
    frame, pcd_tree, pcd_labels, agg_pcd_dict = args

    start_time = datetime.now()
    logger.info(f"Starting propagation for frame: {frame}")

    updated_labels = 0
    total_points = len(agg_pcd_dict[frame]['points'])

    for idx, point in enumerate(agg_pcd_dict[frame]['points']):
        dist, ind = pcd_tree.query(point[:3].reshape(1, -1), k=1)
        if dist[0][0] < 0.37:
            key = ind[0][0]
            agg_pcd_dict[frame]['label'][idx] = int(pcd_labels[key])
            updated_labels += 1

    logger.info(f"Frame '{frame}': Annotated {updated_labels}/{total_points} points")
    log_timing(start_time, f"Label propagation for frame {frame}")

    return frame, agg_pcd_dict[frame]

def propagate_to_agg(pcd, agg_pcd_dict):
    '''
    Propagate nearest-neighbor-based annotations from a reference (aggregated) PCD
    to individual frame PCDs using multiprocessing.
    '''
    logger.info("Starting propagation of labels to aggregated PCD frames.")
    start_time = datetime.now()

    if pcd.shape[1] < 4:
        logger.error("PCD must have at least 4 columns (x, y, z, label).")
        raise ValueError("Input PCD must contain (x, y, z, label) columns.")

    tree = KDTree(pcd[:, :3], leaf_size=3)
    pcd_labels = pcd[:, 3]
    del pcd  # Free up memory

    logger.info(f"KDTree built with {len(pcd_labels)} points.")

    # Prepare arguments for worker processes
    args = [(frame, tree, pcd_labels, agg_pcd_dict) for frame in agg_pcd_dict]

    try:
        with Pool(cpu_count()) as pool:
            logger.info(f"Using {cpu_count()} CPU cores for propagation.")
            results = list(tqdm(
                pool.imap(propagate_to_agg_worker, args),
                total=len(args),
                desc="Propagating labels"
            ))

        # Collect results back into agg_pcd_dict
        for frame, updated_frame_data in results:
            agg_pcd_dict[frame] = updated_frame_data

        log_timing(start_time, "Total label propagation")
        return agg_pcd_dict

    except Exception as e:
        logger.exception("Error during multiprocessing propagation.")
        raise      
        

        
# def update_original_job_build(build, agg_build, jid):
#     '''
#     build: original 100-frame job build
#     agg_build: aggregated frame job build
#     jid: job ID used to locate label file and construct S3 paths
#     '''
#     try:
#         total_start = datetime.now()
#         logger.info(f"Starting update for job ID: {jid}")

#         # Load propagated labels
#         labels_filepath = f"labelkeys/{jid}.json"
#         with open(labels_filepath) as json_file:
#             agg_pcd_dict = json.load(json_file)
#         os.remove(labels_filepath)
#         logger.info(f"Loaded and removed label file: {labels_filepath}")

#         lidar_sensor_id = get_lidar_sensor_id(build['sensor_data']['sensor_meta'])

#         # Generate frame list
#         frames = [{'_id': frame['frame_id']} for frame in build['sensor_data']['frames']]
#         logger.info(f"Collected {len(frames)} frame entries")

#         # Generate masks
#         masks = []
#         logger.info("Creating masks...")
#         for frame in agg_pcd_dict:
#             filename = 'Masks/mask.txt'
#             with open(filename, 'w') as f:
#                 frame_labels_array = np.array(agg_pcd_dict[frame]['label']).ravel().astype(np.int32).tolist()
#                 f.write(str(frame_labels_array))

#             aws.upload_file(BUCKET, filename, TEMP_PCS_MASK_S3_KEY)
#             source_url = aws.url(BUCKET, TEMP_PCS_MASK_S3_KEY)

#             meta = get_meta(jid)
#             dest = f"cl/{meta['client_id']}/pr/{meta['project_id']}/bt/{meta['batch_id']}/jb/{meta['id']}/"
#             luigui_url = convert_to_luigi_url(source_url, 'pointcloud', dest)

#             mask = copy.deepcopy(MASK)
#             mask['_id'] = str(uuid.uuid4())
#             mask['frame_id'] = frame
#             mask['label_url'] = luigui_url
#             mask['sensor_id'] = lidar_sensor_id
#             masks.append(mask)
#         logger.info(f"Generated {len(masks)} masks")

#         # Generate annotations
#         first_frame_id = agg_build['sensor_data']['frames'][0]['frame_id']
#         static_colors = set()
#         used_label_keys = set()
#         label_key_vs_static_track = {}
#         label_key_vs_static_color = {}

#         annotations = []
#         raw_annotations = agg_build['maker_response']['sensor_fusion_v2']['data']['annotations']
#         logger.info(f"Creating annotations from {len(raw_annotations)} raw entries")

#         for frame in tqdm(agg_pcd_dict, desc="Generating annotations"):
#             for ann in raw_annotations:
#                 ann_temp = copy.deepcopy(ann)
#                 ann_temp['frame_id'] = frame
#                 ann_temp['_id'] = str(uuid.uuid4())

#                 label_key = ann_temp['label_key']
#                 if label_key in label_key_vs_static_track:
#                     ann_temp['track_id'] = label_key_vs_static_track[label_key]
#                 else:
#                     label_key_vs_static_track[label_key] = str(uuid.uuid4())
#                     label_key_vs_static_color[label_key] = deepcopy(ann_temp['color'])
#                     ann_temp['track_id'] = label_key_vs_static_track[label_key]

#                 annotations.append(ann_temp)
#                 static_colors.add(ImageColor.getcolor(ann_temp['color'], 'RGB'))
#                 used_label_keys.add(label_key)

#         logger.info(f"Total annotations generated: {len(annotations)}")

#         # Generate static tracks
#         static_tracks = []
#         for k, v in label_key_vs_static_track.items():
#             static_track = deepcopy(track_structure)
#             static_track['_id'] = v
#             static_track['color'] = label_key_vs_static_color[k]
#             static_tracks.append(static_track)
#         logger.info(f"Generated {len(static_tracks)} static tracks")

#         # Sensors
#         sensors = agg_build['maker_response']['sensor_fusion_v2']['data']['sensors']

#         # Update build
#         build['maker_response']['sensor_fusion_v2']['data']['annotations'] = annotations
#         build['maker_response']['sensor_fusion_v2']['data']['sensors'] = sensors
#         build['maker_response']['sensor_fusion_v2']['data']['masks'] = masks
#         build['maker_response']['sensor_fusion_v2']['data']['frames'] = frames
#         build['maker_response']['sensor_fusion_v2']['data']['tracks'] = static_tracks

#         log_timing(total_start, "update_original_job_build")
#         return build

#     except Exception as e:
#         logger.exception("Error occurred during update_original_job_build.")
#         raise        

import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def update_original_job_build(original_job_id, build, agg_build):
    '''
    build : original 100 frame job build
    agg_build : aggregated frame job build
    '''
    
    logging.info(" Loading propagated label data from JSON...")
    labels_filepath = f"labelkeys/{original_job_id}.json"
    with open(labels_filepath) as json_file:
        agg_pcd_dict = json.load(json_file)
    
    logging.info(f" Removing temporary file: {labels_filepath}")
    os.remove(labels_filepath)
    
    logging.info(" Fetching Lidar sensor ID from build metadata...")
    lidar_sensor_id = get_lidar_sensor_id(build['sensor_data']['sensor_meta'])
    
    logging.info(" Extracting frame IDs from original job build...")
    frames = []
    for frame in build['sensor_data']['frames']:
        frames.append({'_id': frame['frame_id']})
        
    logging.info(f" Total frames collected: {len(frames)}")
    
    logging.info(" Creating masks for each frame...")
    os.makedirs('Masks', exist_ok=True)

    for frame in agg_pcd_dict:
        filename = 'Masks/mask.txt'
        with open(filename, 'w') as f:
            frame_labels_array = np.array(agg_pcd_dict[frame]['label'])
            frame_labels_array = frame_labels_array.ravel().astype(np.int32).tolist()
            f.write(str(frame_labels_array))

        logging.info(f" Uploading mask for frame {frame} to S3...")
        aws.upload_file(BUCKET, filename, TEMP_PCS_MASK_S3_KEY)
        source_url = aws.url(BUCKET, TEMP_PCS_MASK_S3_KEY)
        
        meta = get_meta(original_job_id)
        dest = f"cl/{meta['client_id']}/pr/{meta['project_id']}/bt/{meta['batch_id']}/jb/{meta['id']}/"
        luigui_url = convert_to_luigi_url(source_url, 'pointcloud', dest)

        mask = copy.deepcopy(MASK)
        mask['_id'] = str(uuid.uuid4())
        mask['frame_id'] = frame
        mask['label_url'] = luigui_url
        mask['sensor_id'] = lidar_sensor_id
        masks.append(mask)   

    logging.info(f" Masks created: {len(masks)}")
    
    logging.info("🖌 Creating annotations from aggregated build...")
    first_frame_id = agg_build['sensor_data']['frames'][0]['frame_id']
    static_colors = set()
    used_label_keys = set()
    label_key_vs_static_track = {}
    label_key_vs_static_color = {}
    annotations = []

    for frame in tqdm(agg_pcd_dict):
        for ann in agg_build['maker_response']['sensor_fusion_v2']['data']['annotations']:
            ann_temp = copy.deepcopy(ann)
            ann_temp['frame_id'] = frame
            ann_temp['_id'] = str(uuid.uuid4())
            if ann_temp['label_key'] in label_key_vs_static_track:
                ann_temp['track_id'] = label_key_vs_static_track[ann_temp['label_key']]
            else:
                label_key_vs_static_track[ann_temp['label_key']] = str(uuid.uuid4())
                label_key_vs_static_color[ann_temp['label_key']] = deepcopy(ann_temp['color'])
                ann_temp['track_id'] = label_key_vs_static_track[ann_temp['label_key']]
            annotations.append(ann_temp)
            static_colors.add(ImageColor.getcolor(ann_temp['color'], 'RGB'))
            used_label_keys.add(ann_temp['label_key'])

    logging.info(f" Total annotations created: {len(annotations)}")
    
    logging.info(" Creating static tracks...")
    static_tracks = []
    for k, v in label_key_vs_static_track.items():
        static_track = deepcopy(track_structure)
        static_track['_id'] = v
        static_track['color'] = label_key_vs_static_color[k]
        static_tracks.append(static_track)
    
    logging.info(f" Total static tracks created: {len(static_tracks)}")
    
    logging.info(" Updating build data structure with annotations, sensors, masks, frames, and tracks...")
    sensors = agg_build['maker_response']['sensor_fusion_v2']['data']['sensors']
    build['maker_response']['sensor_fusion_v2']['data']['annotations'] = annotations
    build['maker_response']['sensor_fusion_v2']['data']['sensors'] = sensors
    build['maker_response']['sensor_fusion_v2']['data']['masks'] = masks
    build['maker_response']['sensor_fusion_v2']['data']['frames'] = frames
    build['maker_response']['sensor_fusion_v2']['data']['tracks'] = static_tracks
    
    logging.info(" Build update process completed successfully.")
    return build


def get_build_data(flu_id, bearer_token=''):
    try:
        logging.info(f"Fetching build data for flu_id={flu_id}")
        
        api_url = f"https://api.playment.io/v0/build/{flu_id}"
        payload = {}

        if 'bearer' in globals():
            bearer_token = bearer

        if not bearer_token:
            raise Exception("Bearer token not found. Please pass bearer token to function get_build_data(flu_id, bearer_token)")

        headers = {
            'Authorization': bearer_token,
            "X-Caller-Service": "script-internal_functions"
        }

        logging.info(f"Sending request to {api_url}")
        resp1 = requests.get(api_url, headers=headers, data=payload)
        resp1.raise_for_status()
        result = resp1.json()
        logging.info("First API call successful")

        build_url = result.get('build_container', {}).get('BuildUrl')
        if not build_url:
            raise Exception("'BuildUrl' not found in API response.")

        logging.info(f"Fetching build details from {build_url}")
        resp2 = requests.get(build_url)
        resp2.raise_for_status()
        build = resp2.json()
        logging.info("Build data fetched successfully")

        return build

    except Exception as e:
        logging.error(f"Error in get_build_data: {e}")
        return None

def get_text_from_label(label):
    try:
        logging.info(f"Converting label: {label}")
        
        if not isinstance(label, str):
            raise TypeError(f"Expected string, got {type(label).__name__}")
        
        result = label.replace('-', '.')
        logging.info(f"Converted label: {result}")
        
        return result

    except Exception as e:
        logging.error(f"Error in get_text_from_label: {e}")
        return None

def generate_random_color():
    try:
        red = random.randint(0, 255)
        green = random.randint(0, 255)
        blue = random.randint(0, 255)
        color = (red, green, blue)
        logging.info(f"Generated color: {color}")
        return color
    except Exception as e:
        logging.exception(f"Error generating random color: {e}")
        return None

def get_enclosing_points(annotation, points):
    """
    Returns the indices of points within the 3D bounding box (annotation).
    Points are expected to be in the global coordinate system.
    """
    start_time = datetime.now()

    if points.shape[0] == 0:
        logger.info("No points to evaluate.")
        return np.array([])

    try:
        l = annotation['dimensions']['length']
        w = annotation['dimensions']['width']
        h = annotation['dimensions']['height']
        center = annotation['center']
        center_point = np.array([center['x'], center['y'], center['z'], 1])

        radius = max(l, w, h) + 1e-6  # margin
        min_x, max_x = center_point[0] - 2 * radius, center_point[0] + 2 * radius
        min_y, max_y = center_point[1] - 2 * radius, center_point[1] + 2 * radius

        # First pass filter in XY
        filtered_points_indices = np.where(
            (points[:, 0] >= min_x) & (points[:, 0] <= max_x) &
            (points[:, 1] >= min_y) & (points[:, 1] <= max_y)
        )[0]
        logger.info(f"Annotation '{annotation.get('label', 'N/A')}': Filtered {len(filtered_points_indices)} candidates in XY bounds")

        if len(filtered_points_indices) == 0:
            return np.array([])

        filtered_points = points[filtered_points_indices]

        # Transform to annotation coordinate frame
        tm_annot_to_world = annot_to_tm(annotation)
        tm_world_to_annot = np.linalg.inv(tm_annot_to_world)

        # Add 1s column for homogeneous transform
        points_world = np.hstack((filtered_points[:, :3], np.ones((filtered_points.shape[0], 1), np.float32)))
        points_annot = np.dot(tm_world_to_annot, points_world.T).T

        # Append original extra columns (e.g. intensity, labels) if needed
        points_annot = np.hstack([points_annot, filtered_points[:, 3:]])

        # Final 3D bounding box filtering in annotation's local frame
        enclosed_indices = np.where(
            (points_annot[:, 0] >= -l / 2) & (points_annot[:, 0] <= l / 2) &
            (points_annot[:, 1] >= -w / 2) & (points_annot[:, 1] <= w / 2) &
            (points_annot[:, 2] >= -h / 2) & (points_annot[:, 2] <= h / 2)
        )[0]

        bb_points_indices = filtered_points_indices[enclosed_indices]
        logger.info(f"Annotation '{annotation.get('label', 'N/A')}': Enclosed {len(bb_points_indices)} points in bounding box.")

        log_timing(start_time, "get_enclosing_points")
        return bb_points_indices

    except KeyError as e:
        logger.exception(f"Missing expected annotation field: {e}")
        return np.array([])
    except Exception as e:
        logger.exception("Unexpected error in get_enclosing_points")
        return np.array([])
        
def write_pcd(points, pcd_path):

    start_time = datetime.now()

    try:
        if not isinstance(points, np.ndarray):
            raise TypeError("Input 'points' must be a numpy array.")
        if points.shape[1] < 6:
            raise ValueError(f"Expected points array with at least 6 columns, got shape {points.shape}")

        logger.info(f"Writing {points.shape[0]} points to PCD at: {pcd_path}")

        pcdo = o3d.t.geometry.PointCloud({
            'positions': o3d.core.Tensor(points[:, :3], dtype=o3d.core.float32),
            'g': o3d.core.Tensor(points[:, 3:4], dtype=o3d.core.float32),
            'intensity': o3d.core.Tensor(points[:, 4:5], dtype=o3d.core.float32),
            'v': o3d.core.Tensor(points[:, 5:6], dtype=o3d.core.float32)
        })

        success = o3d.t.io.write_point_cloud(pcd_path, pcdo)
        if not success:
            raise IOError(f"Open3D failed to write point cloud to: {pcd_path}")

        log_timing(start_time, "write_pcd")

    except Exception as e:
        logger.exception(f"Failed to write PCD to {pcd_path}")
        raise        
        
        
def get_tm_ego_for_to_client_wfor(ego_ext):
    """
    Returns transformation matrix from ego frame to world frame using position and quaternion heading.
    """
    start_time = datetime.now()
    try:
        q = ego_ext['heading']
        pos = ego_ext['position']

        q_ego_to_world = Quaternion(w=q['w'], x=q['x'], y=q['y'], z=q['z'])
        tm_ego_to_world = q_ego_to_world.transformation_matrix

        tm_ego_to_world[:3, 3] = [pos['x'], pos['y'], pos['z']]

        logger.info("Computed tm_ego_for_to_client_wfor successfully.")
        log_timing(start_time, "get_tm_ego_for_to_client_wfor")
        return tm_ego_to_world

    except Exception as e:
        logger.exception("Failed to compute ego-to-world transformation matrix.")
        raise

def get_tm_annotation_for_to_ml_wfor(annotation_data):
    """
    Returns transformation matrix from annotation frame to world frame using center and rotation.
    """
    start_time = datetime.now()
    try:
        q = annotation_data['rotation']
        center = annotation_data['center']

        q_annotation_to_world = Quaternion(
            q['_w'], q['_x'], q['_y'], q['_z']
        )

        tm_annotation = q_annotation_to_world.transformation_matrix
        tm_annotation[0][3] = center['x']
        tm_annotation[1][3] = center['y']
        tm_annotation[2][3] = center['z']

        logger.info("Computed tm_annotation_for_to_ml_wfor successfully.")
        log_timing(start_time, "get_tm_annotation_for_to_ml_wfor")
        return tm_annotation

    except Exception as e:
        logger.exception("Failed to compute annotation-to-world transformation matrix.")
        raise        
        
        
def get_annotation_coords(ann):
    """
    Returns the 4D homogeneous center coordinate of the annotation.
    """
    start_time = datetime.now()
    try:
        center = ann['center']
        point = np.array([center['x'], center['y'], center['z'], 1])
        logger.info(f"Extracted annotation center: {point[:3]}")
        log_timing(start_time, "get_annotation_coords")
        return point

    except KeyError as e:
        logger.exception(f"Missing field in annotation data: {e}")
        raise
    except Exception as e:
        logger.exception("Unexpected error in get_annotation_coords")
        raise


def make_ann(annotation_data, tm_annotation_for_to_client_wfor):
    """
    Updates an annotation's rotation and center using a transformation matrix.
    """
    start_time = datetime.now()
    try:
        q = Quaternion(matrix=tm_annotation_for_to_client_wfor)

        annotation_data['rotation']['_w'] = q.w
        annotation_data['rotation']['_x'] = q.x
        annotation_data['rotation']['_y'] = q.y
        annotation_data['rotation']['_z'] = q.z

        annotation_data['center']['x'] = tm_annotation_for_to_client_wfor[0][3]
        annotation_data['center']['y'] = tm_annotation_for_to_client_wfor[1][3]
        annotation_data['center']['z'] = tm_annotation_for_to_client_wfor[2][3]

        logger.info(f"Updated annotation center to: "
                    f"({annotation_data['center']['x']}, "
                    f"{annotation_data['center']['y']}, "
                    f"{annotation_data['center']['z']})")

        log_timing(start_time, "make_ann")
        return annotation_data

    except Exception as e:
        logger.exception("Failed to update annotation with transformation matrix.")
        raise        

STATIC_CLASSES = ['non_drivable_ground',
'drivable_region_lane',
'drivable_region_parking lot',
'drivable_region_bike_lane',
'extended_drivable_region_shoulder',
'extended_drivable_region_sidewalk',
'extended_drivable_region_driveway',
'traffic_island',
'parking_boundary',
'lane_boundary_solid',
'lane_boundary_dashed',
'lane_boundary_double',
'lane_boundary_solid_dashed',
'lane_boundary_double_dashed',
'lane_boundary_other',
'reflective_markers_generic',
'railway_track',
'road_marking_stop_line',
'road_marking_left_turn_arrow',
'road_marking_right_turn_arrow',
'road_marking_straight_arrow',
'road_marking_left_straight_arrow',
'road_marking_right_straight_arrow',
'road_marking_left_right_arrow',
'road_marking_road_text',
'road_marking_stop_text',
'road_marking_keep_clear',
'road_marking_railway_crossing',
'road_marking_crosswalk',
'road_marking_bike_lane',
'road_marking_other',
'curb',
'barrier',
'roadside',
'building',
'fence',
'other_structure',
'vegetation',
'unknown',
'walkable_area_generic',
'walkable_area_carpet',
'walkable_area_seating',
'walkable_area_booth',
'generic_obstacle',
'negative_obstacle',
'traffic_items_cone',
'traffic_item_delineator',
'traffic_item_generic',
'hydrant',
'traffic_sign_generic',
'traffic_sign_stop',
'traffic_sign_directional',
'traffic_sign_speed_limit',
'pole',
'trunk',
'traffic_sign_light',
'vegetation',
'stop line',
'road boundary',
'pedestrian crossing',
'lane line',
'traffic_sign_yield',
'Overhead Structure']
        
        