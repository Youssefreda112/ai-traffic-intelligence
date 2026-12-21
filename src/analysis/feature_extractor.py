# feature_extractor

class FeatureExtractor:

    def extract(self, vehicles=None, counts=None, frame_width=1280, frame_height=720, **kwargs):
        if vehicles is None and "tracked_objects" in kwargs:
            vehicles = kwargs["tracked_objects"]
        if vehicles is None:
            vehicles = []
        if counts is None:
            counts = {"in_count": 0, "out_count": 0}

        cars = 0
        motorcycles = 0
        buses = 0
        trucks = 0

        for vehicle in vehicles:

            vehicle_type = vehicle["class_name"]

            if vehicle_type == "car":
                cars += 1

            elif vehicle_type == "motorcycle":
                motorcycles += 1

            elif vehicle_type == "bus":
                buses += 1

            elif vehicle_type == "truck":
                trucks += 1

        total = len(vehicles)

        area = frame_width * frame_height

        density = total / area if area else 0

        return {
            "vehicle_count": total,
            "cars": cars,
            "motorcycles": motorcycles,
            "buses": buses,
            "trucks": trucks,
            "in_count": counts["in_count"],
            "out_count": counts["out_count"],
            "density": density
        }
