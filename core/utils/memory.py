import math
import random

class MemoryItem:
    def __init__(self, data=None, uncertainty=0, age=0, confidence=0.0, domain=None):
        self.data = data
        self.uncertainty = uncertainty
        self.age = age
        self.confidence = confidence  
        self.domain = domain

    def increase_age(self):
        if not self.empty():
            self.age += 1

    def get_data(self):
        return self.data, self.uncertainty, self.age, self.confidence, self.domain

    def empty(self):
        return self.data == "empty"

class CSTU:
    def __init__(self, capacity, num_class, lambda_t=1.0, lambda_u=1.0):
        self.capacity = capacity
        self.num_class = num_class
        self.per_class = self.capacity / self.num_class
        self.lambda_t = lambda_t
        self.lambda_u = lambda_u

        self.data: list[list[MemoryItem]] = [[] for _ in range(self.num_class)]

    def get_occupancy(self):
        occupancy = 0
        for data_per_cls in self.data:
            occupancy += len(data_per_cls)
        return occupancy

    def per_class_dist(self):
        per_class_occupied = [0] * self.num_class
        for cls, class_list in enumerate(self.data):
            per_class_occupied[cls] = len(class_list)
        return per_class_occupied

    def add_instance(self, instance):
        assert (len(instance) == 3)
        x, prediction, uncertainty = instance
        new_item = MemoryItem(data=x, uncertainty=uncertainty, age=0)
        new_score = self.heuristic_score(0, uncertainty)
        if self.remove_instance(prediction, new_score):
            self.data[prediction].append(new_item)
        self.add_age()

    def remove_instance(self, cls, score):
        class_list = self.data[cls]
        class_occupied = len(class_list)
        all_occupancy = self.get_occupancy()
        if class_occupied < self.per_class:
            if all_occupancy < self.capacity:
                return True
            else:
                majority_classes = self.get_majority_classes()
                return self.remove_from_classes(majority_classes, score)
        else:
            return self.remove_from_classes([cls], score)

    def remove_from_classes(self, classes: list[int], score_base):
        max_class = None
        max_index = None
        max_score = None
        for cls in classes:
            for idx, item in enumerate(self.data[cls]):
                uncertainty = item.uncertainty
                age = item.age
                score = self.heuristic_score(age=age, uncertainty=uncertainty)
                if max_score is None or score >= max_score:
                    max_score = score
                    max_index = idx
                    max_class = cls

        if max_class is not None:
            if max_score > score_base:
                self.data[max_class].pop(max_index)
                return True
            else:
                return False
        else:
            return True

    def get_majority_classes(self):
        per_class_dist = self.per_class_dist()
        max_occupied = max(per_class_dist)
        classes = []
        for i, occupied in enumerate(per_class_dist):
            if occupied == max_occupied:
                classes.append(i)
        return classes

    def heuristic_score(self, age, uncertainty):
        return self.lambda_t * 1 / (1 + math.exp(-age / self.capacity)) + self.lambda_u * uncertainty / math.log(self.num_class)

    def add_age(self):
        for class_list in self.data:
            for item in class_list:
                item.increase_age()
        return

    def get_memory(self):
        tmp_data = []
        tmp_labels = []
        tmp_age = []
        tmp_conf = []
        for cls in range(self.num_class):
            for item in self.data[cls]:
                tmp_data.append(item.data)
                tmp_labels.append(cls)
                tmp_age.append(item.age)
                tmp_conf.append(item.confidence)

        tmp_age = [x / self.capacity for x in tmp_age]

        return tmp_data, tmp_labels, tmp_age, tmp_conf


class CRMBItem:
    def __init__(self, data, confidence):
        self.data = data
        self.confidence = confidence


class CRMB:
    """Maintain a time-decayed reservoir for each predicted class.

    Half-life is measured in arriving samples across all classes. Each class
    stores full items and at most one partial item, included on read with
    probability equal to the fractional part of its expected sample size.
    """

    _EPSILON = 1e-10

    def __init__(self, num_class, per_class, confidence_threshold, half_life):
        if int(num_class) != num_class or num_class <= 0:
            raise ValueError("num_class must be a positive integer")
        if int(per_class) != per_class or per_class <= 0:
            raise ValueError("per_class must be a positive integer")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        if half_life <= 0:
            raise ValueError("half_life must be positive")

        self.num_class = int(num_class)
        self.per_class = int(per_class)
        self.capacity = self.num_class * self.per_class
        self.confidence_threshold = float(confidence_threshold)
        self.half_life = float(half_life)
        self.gamma = math.exp(-math.log(2.0) / self.half_life)

        self.data = [[] for _ in range(self.num_class)]
        self.partial = [None for _ in range(self.num_class)]
        self.sample_size = [0.0 for _ in range(self.num_class)]
        self.W = [0.0 for _ in range(self.num_class)]
        self.rho = [1.0 for _ in range(self.num_class)]
        self.S = [0.0 for _ in range(self.num_class)]
        self.V = [0.0 for _ in range(self.num_class)]

        self._sample_cache = None
        self._class_dist_cache = None

    @classmethod
    def _normalize_size(cls, size):
        size = max(0.0, float(size))
        nearest_integer = round(size)
        if nearest_integer > 0 and math.isclose(
            size,
            nearest_integer,
            rel_tol=0.0,
            abs_tol=cls._EPSILON,
        ):
            return float(nearest_integer)
        return size

    @classmethod
    def _fractional_part(cls, size):
        size = cls._normalize_size(size)
        return size - math.floor(size)

    @staticmethod
    def _swap_one(full_items, partial_item):
        target_index = random.randrange(len(full_items))
        new_partial = full_items.pop(target_index)
        if partial_item is not None:
            full_items.append(partial_item)
        return full_items, new_partial

    @staticmethod
    def _move_one(full_items):
        target_index = random.randrange(len(full_items))
        new_partial = full_items.pop(target_index)
        return full_items, new_partial

    @classmethod
    def _downsample(cls, full_items, partial_item, sample_size, ratio):
        sample_size = cls._normalize_size(sample_size)
        if sample_size == 0.0:
            return [], None, 0.0
        if ratio < -cls._EPSILON or ratio > 1.0 + cls._EPSILON:
            raise ValueError(f"downsample ratio must be in [0, 1], got {ratio}")

        ratio = min(1.0, max(0.0, float(ratio)))
        if ratio == 1.0:
            return list(full_items), partial_item, sample_size

        new_size = cls._normalize_size(ratio * sample_size)
        if new_size == 0.0:
            return [], None, 0.0

        old_fraction = cls._fractional_part(sample_size)
        new_fraction = cls._fractional_part(new_size)
        old_floor = math.floor(sample_size)
        new_floor = math.floor(new_size)
        output_full = list(full_items)
        output_partial = partial_item
        uniform = random.random()

        if new_floor == 0:
            keep_old_partial_probability = old_fraction / sample_size
            if uniform > keep_old_partial_probability:
                output_full, output_partial = cls._swap_one(
                    output_full,
                    output_partial,
                )
            output_full = []
        elif new_floor == old_floor:
            denominator = 1.0 - new_fraction
            no_swap_probability = (
                1.0 - ratio * old_fraction
            ) / denominator
            no_swap_probability = min(1.0, max(0.0, no_swap_probability))
            if uniform > no_swap_probability:
                output_full, output_partial = cls._swap_one(
                    output_full,
                    output_partial,
                )
        elif uniform <= ratio * old_fraction:
            output_full = random.sample(output_full, new_floor)
            output_full, output_partial = cls._swap_one(
                output_full,
                output_partial,
            )
        else:
            output_full = random.sample(output_full, new_floor + 1)
            output_full, output_partial = cls._move_one(output_full)

        if new_fraction == 0.0:
            output_partial = None

        return output_full, output_partial, new_size

    @classmethod
    def _union(cls, first, second):
        first_full, first_partial, first_size = first
        second_full, second_partial, second_size = second
        first_size = cls._normalize_size(first_size)
        second_size = cls._normalize_size(second_size)

        if first_size == 0.0:
            return list(second_full), second_partial, second_size
        if second_size == 0.0:
            return list(first_full), first_partial, first_size

        combined_size = cls._normalize_size(first_size + second_size)
        first_fraction = cls._fractional_part(first_size)
        second_fraction = cls._fractional_part(second_size)
        fraction_sum = first_fraction + second_fraction
        output_full = list(first_full) + list(second_full)

        if first_fraction == 0.0 and second_fraction == 0.0:
            return output_full, None, combined_size
        if first_fraction == 0.0:
            return output_full, second_partial, combined_size
        if second_fraction == 0.0:
            return output_full, first_partial, combined_size

        uniform = random.random()
        if fraction_sum < 1.0 - cls._EPSILON:
            first_probability = first_fraction / fraction_sum
            output_partial = (
                first_partial if uniform <= first_probability else second_partial
            )
        elif math.isclose(
            fraction_sum,
            1.0,
            rel_tol=0.0,
            abs_tol=cls._EPSILON,
        ):
            output_partial = None
            selected_partial = (
                first_partial if uniform <= first_fraction else second_partial
            )
            output_full.append(selected_partial)
        else:
            denominator = (1.0 - first_fraction) + (1.0 - second_fraction)
            first_probability = (1.0 - first_fraction) / denominator
            if uniform <= first_probability:
                output_partial = first_partial
                output_full.append(second_partial)
            else:
                output_partial = second_partial
                output_full.append(first_partial)

        return output_full, output_partial, combined_size

    def _refresh_sample_cache(self):
        # Keep memory, occupancy and class counts consistent until the next write.
        memory_data = []
        memory_labels = []
        memory_confidence = []
        class_dist = [0 for _ in range(self.num_class)]

        for cls in range(self.num_class):
            sampled_items = list(self.data[cls])
            fraction = self._fractional_part(self.sample_size[cls])
            if (
                self.partial[cls] is not None
                and random.random() < fraction
            ):
                sampled_items.append(self.partial[cls])

            class_dist[cls] = len(sampled_items)
            for item in sampled_items:
                memory_data.append(item.data)
                memory_labels.append(cls)
                memory_confidence.append(item.confidence)

        self._sample_cache = (
            memory_data,
            memory_labels,
            memory_confidence,
        )
        self._class_dist_cache = class_dist

    def _ensure_sample_cache(self):
        if self._sample_cache is None:
            self._refresh_sample_cache()

    def add_instance(self, instance):
        """Process one (image, pseudo-label, confidence) in stream order."""
        data, prediction, confidence = instance
        prediction = int(prediction)
        confidence = float(confidence)
        if not 0 <= prediction < self.num_class:
            raise ValueError(f"prediction must be in [0, {self.num_class})")

        # Compare against prior history, then count even rejected predictions.
        if self.V[prediction] > 0.0:
            historical_confidence = (
                self.S[prediction] / self.V[prediction]
            )
            threshold = max(
                self.confidence_threshold,
                historical_confidence,
            )
        else:
            threshold = self.confidence_threshold
        is_qualified = confidence >= threshold

        self.S = [self.gamma * value for value in self.S]
        self.V = [self.gamma * value for value in self.V]
        self.S[prediction] += confidence
        self.V[prediction] += 1.0

        new_item = None
        if is_qualified:
            new_item = CRMBItem(
                data=data.detach().cpu().clone(),
                confidence=confidence,
            )

        # All classes decay at each step. Only qualified samples add weight.
        for cls in range(self.num_class):
            has_new_item = is_qualified and cls == prediction
            new_weight = self.gamma * self.W[cls] + int(has_new_item)
            new_rho = (
                min(1.0, self.per_class / new_weight)
                if new_weight > 0.0
                else 1.0
            )
            old_ratio = self.gamma * new_rho / self.rho[cls]

            old_latent = self._downsample(
                self.data[cls],
                self.partial[cls],
                self.sample_size[cls],
                old_ratio,
            )
            if has_new_item:
                new_latent = self._downsample(
                    [new_item],
                    None,
                    1.0,
                    new_rho,
                )
                latent = self._union(old_latent, new_latent)
            else:
                latent = old_latent

            self.data[cls], self.partial[cls], self.sample_size[cls] = latent
            self.W[cls] = new_weight
            self.rho[cls] = new_rho

        self._sample_cache = None
        self._class_dist_cache = None

    def get_memory(self):
        """Return CPU images, pseudo-labels and stored teacher confidences."""
        self._ensure_sample_cache()
        return tuple(list(values) for values in self._sample_cache)

    def get_occupancy(self):
        self._ensure_sample_cache()
        return sum(self._class_dist_cache)

    def per_class_dist(self):
        self._ensure_sample_cache()
        return list(self._class_dist_cache)
