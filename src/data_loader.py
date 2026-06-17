import os
import random
import glob
import re
from PIL import Image


class RGBNT201Dataset:
    """
    支持 RGBNT201 数据集的单模态文件夹（RGB / NI / TI）。
    文件命名：000009_cam3_1_00.jpg
      - 000009 : person ID
      - cam3   : camera ID
      - 1      : 忽略
      - 00     : 图片序号
    用法：
        dataset = RGBNT201Dataset("/path/to/train_171/NI")
        query_paths, gallery_paths, gt_idx = dataset.get_test_case(gallery_size=10, query_size=1)
    """

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.image_paths = self._get_image_paths(data_dir)
        print(f"[RGBNT201] Loaded {len(self.image_paths)} images from {data_dir}")

    def _get_image_paths(self, directory):
        if not os.path.exists(directory):
            return []
        return [
            os.path.join(directory, f)
            for f in os.listdir(directory)
            if f.lower().endswith(".jpg")
        ]

    def _parse_filename(self, filepath):
        """返回 (pid: int, camid: str)，解析失败返回 (-1, '')。"""
        basename = os.path.basename(filepath)
        parts = basename.split("_")
        if len(parts) < 2:
            return -1, ""
        try:
            pid = int(parts[0])
        except ValueError:
            return -1, ""
        camid = parts[1]   # e.g. "cam3"
        return pid, camid

    def get_test_case(self, gallery_size=10, query_size=1, mode="random"):
        """
        返回 (query_paths, gallery_paths, ground_truth_idx)。
        策略：
          - 随机选一个 pid，从其图片中随机挑选 query_size 张作为 query（来自某一 camid）
          - gallery 包含：至少 1 张该 pid 的其他 camid 图片（positive），
            其余用不同 pid 的图片填充（negatives）
        """
        all_parsed = [(p, *self._parse_filename(p)) for p in self.image_paths]
        all_parsed = [(p, pid, cam) for p, pid, cam in all_parsed if pid != -1]

        pid_to_images = {}
        for p, pid, cam in all_parsed:
            pid_to_images.setdefault(pid, []).append((p, cam))

        # 找到有 ≥2 张图的 pid（最好跨 camera），最多尝试 20 次
        for _ in range(20):
            pid = random.choice(list(pid_to_images.keys()))
            images = pid_to_images[pid]  # [(path, cam), ...]
            cameras = list({cam for _, cam in images})
            if len(cameras) < 2 or len(images) < 2:
                continue

            # query：从随机一个 camera 抽 query_size 张
            query_cam = random.choice(cameras)
            query_pool = [p for p, cam in images if cam == query_cam]
            selected_query = random.sample(query_pool, min(len(query_pool), query_size))

            # positive：同 pid 但不同 camera 的图片
            positives = [p for p, cam in images if cam != query_cam]
            if not positives:
                continue

            target_positive = random.choice(positives)

            # negatives：其他 pid 的图片
            negatives = [p for p, pid2, cam in all_parsed if pid2 != pid]

            num_neg = gallery_size - 1
            selected_neg = random.sample(negatives, min(len(negatives), num_neg))

            gallery = [target_positive] + selected_neg
            random.shuffle(gallery)
            gt_idx = gallery.index(target_positive)

            return selected_query, gallery, gt_idx

        raise RuntimeError("Could not find a valid test case. Check dataset integrity.")


class Market1501Dataset:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        # Check paths - using raw strings or forward slashes to avoid escape issues
        self.query_dir = os.path.join(data_dir, "query")
        # Handle potential multiple directory structures for gallery
        test_dir = os.path.join(data_dir, "bounding_box_test")
        if not os.path.exists(test_dir):
             # Fallback if structure is slightly different
             test_dir = os.path.join(data_dir, "gt_bbox") # Or wherever gallery is
        
        self.gallery_dir = test_dir
        
        self.query_paths = self._get_image_paths(self.query_dir)
        self.gallery_paths = self._get_image_paths(self.gallery_dir)
        
        print(f"Loaded {len(self.query_paths)} query images and {len(self.gallery_paths)} gallery images.")

    def _get_image_paths(self, directory):
        if not os.path.exists(directory):
            return []
        # Return logical paths
        return [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(".jpg")]

    def _parse_filename(self, filename):
        # 0001_c1s1_001051_00.jpg
        # returns pid, camid
        basename = os.path.basename(filename)
        if not basename.endswith(".jpg"):
            return -1, -1
        parts = basename.split("_")
        pid = int(parts[0])
        camid = parts[1]
        return pid, camid

    def get_test_case(self, gallery_size=10, query_size=1, mode="random"):
        """
        Returns a single test case:
        - query_paths: List[str]
        - gallery_paths: List[str] (contains at least one match)
        - ground_truth_idx: int (index of the match in gallery_paths)
        """
        # 1. Pick a query PID that has enough positive matches
        all_pids = set(self._parse_filename(p)[0] for p in self.query_paths)
        
        # Simple sampling logic to support multi-query
        random_query_pid = random.choice(list(all_pids))
        
        # Get all query images for this PID
        query_pool = [p for p in self.query_paths if self._parse_filename(p)[0] == random_query_pid]
        
        # Sample query_size images
        selected_query_paths = random.sample(query_pool, min(len(query_pool), query_size))
        
        # 2. Find positives in gallery
        gallery_full = [(p, *self._parse_filename(p)) for p in self.gallery_paths]
        
        positives = [p for (p, pid, cam) in gallery_full if pid == random_query_pid]
        negatives = [p for (p, pid, cam) in gallery_full if pid != random_query_pid]
        
        if not positives:
            # Retry if no match found for this query pid
            return self.get_test_case(gallery_size, query_size, mode)
            
        # 3. Sample gallery
        # Ensure we have at least one positive
        target_positive = random.choice(positives)
        
        # Fill rest with negatives
        num_negatives = gallery_size - 1
        curr_negatives = random.sample(negatives, min(len(negatives), num_negatives))
        
        # Combine
        gallery_subset = [target_positive] + curr_negatives
        random.shuffle(gallery_subset)
        
        # Find index
        gt_idx = gallery_subset.index(target_positive)
        
        return selected_query_paths, gallery_subset, gt_idx
