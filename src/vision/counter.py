# Directional vehicle counter across a virtual detection line

# Counts vehicles crossing a horizontal line with direction and class breakdown
class VehicleCounter:

    # Initializes counting line coordinate, counters, and vehicle position memory
    def __init__(self, line_y):
        self.line_y = line_y
        self.counted_ids = set()
        self.previous_positions = {}
        self.in_count = 0
        self.out_count = 0
        self.class_counts = {
            "car": 0,
            "motorcycle": 0,
            "bus": 0,
            "truck": 0,
        }

    # Extracts vehicle id, center coordinate, and class name from input object
    def _extract_vehicle_info(self, vehicle):
        if hasattr(vehicle, "track_id"):
            v_id = vehicle.track_id
            center = vehicle.center
            cls_name = vehicle.class_name
        else:
            v_id = vehicle["id"] if "id" in vehicle else vehicle["track_id"]
            center = vehicle["center"]
            cls_name = vehicle.get("class_name", "car")
        return v_id, center, cls_name

    # Updates vehicle positions, detects line crossings, and increments tallies
    def update(self, vehicles):
        current_active_ids = set()

        for vehicle in vehicles:
            v_id, center, cls_name = self._extract_vehicle_info(vehicle)
            current_active_ids.add(v_id)
            curr_x, curr_y = center

            # Check if we have seen this vehicle in previous frames
            if v_id in self.previous_positions:
                prev_x, prev_y = self.previous_positions[v_id]

                # Vehicle moving downward across the line (IN traffic flow)
                if prev_y < self.line_y <= curr_y:
                    if v_id not in self.counted_ids:
                        self.in_count += 1
                        self.class_counts[cls_name] = self.class_counts.get(cls_name, 0) + 1
                        self.counted_ids.add(v_id)

                # Vehicle moving upward across the line (OUT traffic flow)
                elif prev_y > self.line_y >= curr_y:
                    if v_id not in self.counted_ids:
                        self.out_count += 1
                        self.class_counts[cls_name] = self.class_counts.get(cls_name, 0) + 1
                        self.counted_ids.add(v_id)

            # Store current position for comparison in the next frame
            self.previous_positions[v_id] = (curr_x, curr_y)

        # Clean up memory for vehicle IDs that have left the scene
        inactive_ids = [vid for vid in self.previous_positions if vid not in current_active_ids]
        for vid in inactive_ids:
            del self.previous_positions[vid]

        return self.get_counts()

    # Returns current traffic count summary including directional and class tallies
    def get_counts(self):
        return {
            "in_count": self.in_count,
            "out_count": self.out_count,
            "total_count": self.in_count + self.out_count,
            "class_counts": self.class_counts.copy(),
        }

    # Resets all counts, counted IDs, and vehicle tracking history
    def reset(self):
        self.counted_ids.clear()
        self.previous_positions.clear()
        self.in_count = 0
        self.out_count = 0
        for cls_name in self.class_counts:
            self.class_counts[cls_name] = 0


# Backward compatibility alias
Counter = VehicleCounter
