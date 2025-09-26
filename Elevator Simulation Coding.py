import simpy
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from datetime import timedelta

pd.set_option("display.max_rows", None)
desired_width=320
pd.set_option('display.width', desired_width)
np.set_printoptions(linewidth=desired_width)
pd.set_option('display.max_columns',10)

NUM_FLOORS = 5
ELEVATOR_CAPACITY = 8
SIMULATION_TIME = 1440 # 24 hours
INTERVAL = 15
TRAVEL_TIME_PER_FLOOR = 0.24 # 15 seconds 
DOOR_OPEN_TIME = 0.08 # 5 seconds
ELEVATOR_COST = 100000
NUM_ELEVATORS = 3


class Passenger:
    def __init__(
        self,
        passenger_id,
        start_floor,
        destination_floor,
        arrival_time = None,
        boarding_time=None,
        elevator_id=None,
        exit_time = None,
        inter_arrival = None
    ):
        self.passenger_id = passenger_id
        self.start_floor = start_floor
        self.destination_floor = destination_floor
        self.arrival_time = arrival_time
        self.boarding_time = boarding_time
        self.elevator_id = elevator_id
        self.exit_time = exit_time


class ElevatorSystem:
    def __init__(self, env, num_elevators):
        self.env = env
        self.num_floors = NUM_FLOORS
        # Create elevators.
        self.elevators = [Elevator(env, i, self) for i in range(num_elevators)]

        # Add event signal for new passengers
        self.new_passenger_event = env.event()

        # Timing statistics.
        self.waiting_times = []  # (boarding_time - arrival_time)
        self.transit_times = []  # (exit_time - boarding_time)

        # Usage stats per interval: {interval: {(elevator_id, action): count}}
        self.usage_stats = defaultdict(lambda: defaultdict(int))

        # Track skipped boardings (when elevator is full), by floor.
        self.skipped_tracker = defaultdict(int)

        # Floor-level resources to simulate waiting queue (one per floor).
        self.floor_resources = {
            floor: simpy.Resource(env, capacity=8) for floor in range(self.num_floors)
        }
        # Dictionary for waiting calls: floor -> list of waiting passengers.
        self.calls = {}

    def notify_new_passenger(self):
        # Trigger the signal and create a new event for future notifications
        event = self.new_passenger_event
        self.new_passenger_event = self.env.event()  # Reset for next notification
        event.succeed()
        # Trigger the event

    def record_usage(self, elevator_id, action):
        interval = self.get_interval(self.env.now)
        self.usage_stats[interval][(elevator_id, action)] += 1

    def get_interval(self, current_time):
        # Label interval based on 15-minute blocks (e.g., 0.25 for 15 minutes).
        interval_number = current_time // INTERVAL
        return round(interval_number * 0.25, 2)

    def add_call(self, passenger):
        floor = passenger.start_floor
        if floor not in self.calls:
            self.calls[floor] = []
        self.calls[floor].append(passenger)


class Elevator:
    def __init__(self, env, id, system):
        self.env = env
        self.id = id
        self.system = system
        self.capacity = ELEVATOR_CAPACITY
        self.current_floor = 0  # Starting floor.
        self.door_open = False
        self.people = []  # List of onboard passengers.
        self.occupancy_over_time = []  # Log occupancy over time.
        # Start occupancy logging and operating processes.
        env.process(self.log_occupancy())
        env.process(self.operate())

    def log_occupancy(self):
        while True:
            self.occupancy_over_time.append((self.env.now, len(self.people)))
            yield self.env.timeout(0.5)

    def operate(self):
        while True:
            # Wait for signal if no passengers and no calls
            if not self.people and not self.system.calls:
                yield self.system.new_passenger_event
                self.system.new_passenger_event = self.env.event()
                # Reset event

            if self.people:
                # Serve current passengers first
                next_floor = self._get_next_passenger_destination()
                if next_floor is not None:
                    yield from self._move_to_floor(next_floor)
                else:
                    # No passenger destinations - check for waiting calls
                    yield from self._handle_waiting_calls()
            else:
                # No passengers - respond to waiting calls
                yield from self._handle_waiting_calls()

    def _get_next_passenger_destination(self):
        # Determine next floor to serve current passengers
        up_stops = {
            p.destination_floor
            for p in self.people
            if p.destination_floor > self.current_floor
        }
        down_stops = {
            p.destination_floor
            for p in self.people
            if p.destination_floor < self.current_floor
        }

        if up_stops:
            # Next floor going up
            return min(up_stops)
        elif down_stops:
            # Next floor going down
            return min(down_stops)
        return None

    def _move_to_floor(self, floor):
        # Move elevator to specified floor and open doors
        distance = abs(floor - self.current_floor)
        yield self.env.timeout(distance * TRAVEL_TIME_PER_FLOOR)
        self.current_floor = floor
        yield from self.open_doors()

    def _handle_waiting_calls(self):
        # Respond to waiting passenger calls or idle
        if self.system.calls:
            target = self.select_target_floor()
            yield from self._move_to_floor(target)
        else:
            yield self.env.timeout(0.2)  # Brief pause when idle

    def select_target_floor(self):
        # Compute a score for each floor with waiting calls.
        def score(floor):
            waiting_times = [
                self.env.now - p.arrival_time for p in self.system.calls[floor]
            ]
            return max(waiting_times) / (abs(floor - self.current_floor) + 1)

        return max(self.system.calls.keys(), key=score)

    def open_doors(self):
        self.door_open = True
        yield self.env.timeout(DOOR_OPEN_TIME)
        self.door_open = False

    def board(self, passenger):
        if len(self.people) <= self.capacity:
            self.people.append(passenger)
            passenger.elevator_id = self.id  # Set current elevator.
            passenger.used_elevator = self.id  # Record which elevator was used.
            self.system.record_usage(self.id, "board")
            # Remove passenger from waiting calls if present.
            if passenger.start_floor in self.system.calls:
                try:
                    self.system.calls[passenger.start_floor].remove(passenger)
                    if not self.system.calls[passenger.start_floor]:
                        del self.system.calls[passenger.start_floor]
                except ValueError:
                    pass
            return True
        else:
            # Elevator is full: count as skipped.
            self.system.skipped_tracker[self.current_floor] += 1
            return False

    def exit(self, passenger):
        if passenger in self.people:
            self.people.remove(passenger)
            self.system.record_usage(self.id, "exit")
            return True
        return False


class BuildingSimulation:
    def __init__(self, env, num_elevators):
        self.env = env
        self.system = ElevatorSystem(env, num_elevators)
        self.passenger_count = 0
        self.completed_passengers = ([])
        self.wait_dict = defaultdict(list)
        self.transit_dict = defaultdict(list)

    def generate_passengers(self):
        while self.env.now < 1440:
            if self.env.now < 315:  ## 5:15AM
                inter_arrival = np.random.normal(loc=19, scale=3)
                start_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.188, 0.252, 0.063, 0.063, 0.434])
                destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.250, 0.500, 0.062, 0.000, 0.188])
                while start_floor == destination_floor:
                    destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.250, 0.500, 0.062, 0.000, 0.188])

            elif self.env.now > 315 and self.env.now < 360:
                inter_arrival = np.random.normal(loc=0.223, scale=0.1)
                start_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.500, 0.495, 0.000, 0.000, 0.005])
                destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.005, 0.088, 0.230, 0.284, 0.393])
                while start_floor == destination_floor:
                    destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.005, 0.088, 0.230, 0.284, 0.393])

            elif self.env.now > 360 and self.env.now < 435:
                inter_arrival = np.random.normal(loc=38, scale=2)
                start_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.300, 0.100, 0.100, 0.100, 0.400])
                destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.000, 0.400, 0.100, 0.100, 0.400])
                while start_floor == destination_floor:
                    destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.000, 0.400, 0.100, 0.100, 0.400])

            elif self.env.now > 435 and self.env.now < 540:
                inter_arrival = abs(np.random.normal(loc=0.099, scale=0.05))
                start_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.464, 0.519, 0.001, 0.000, 0.016])
                destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.006, 0.081, 0.209, 0.274, 0.430])
                while start_floor == destination_floor:
                    destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.006, 0.081, 0.209, 0.274, 0.430])

            elif self.env.now > 540 and self.env.now < 690:
                inter_arrival = abs(np.random.normal(loc=0.511, scale=0.2))
                start_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.282, 0.262, 0.044, 0.058, 0.354])
                destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.225, 0.270, 0.055, 0.068, 0.382])
                while start_floor == destination_floor:
                    destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.225, 0.270, 0.055, 0.068, 0.382])

            elif self.env.now > 690 and self.env.now < 840:
                inter_arrival = abs(np.random.normal(loc=0.094, scale=0.05))
                start_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.105, 0.456, 0.093, 0.132, 0.214])
                destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.080, 0.422, 0.107, 0.154, 0.237])
                while start_floor == destination_floor:
                    destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.080, 0.422, 0.107, 0.154, 0.237])

            elif self.env.now > 840 and self.env.now < 960:
                inter_arrival = abs(np.random.normal(loc=0.5, scale=0.2))
                start_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.138, 0.175, 0.108, 0.101, 0.478])
                destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.352, 0.359, 0.011, 0.011, 0.267])
                while start_floor == destination_floor:
                    destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.352, 0.359, 0.011, 0.011, 0.267])

            elif self.env.now > 960 and self.env.now < 1080:
                inter_arrival = abs(np.random.normal(loc=0.2, scale=0.1))
                start_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.013, 0.087, 0.197, 0.270, 0.433])
                destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.493, 0.479, 0.000, 0.001, 0.027])
                while start_floor == destination_floor:
                    destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.493, 0.479, 0.000, 0.001, 0.027])

            elif self.env.now > 1080 and self.env.now < 1155:
                inter_arrival = abs(np.random.normal(loc=0.28, scale=0.15))
                start_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.000, 0.100, 0.245, 0.276, 0.379])
                destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.439, 0.557, 0.004, 0.000, 0.000])
                while start_floor == destination_floor:
                    destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.439, 0.557, 0.004, 0.000, 0.000])

            elif self.env.now > 1155 and self.env.now < 1440:
                inter_arrival = abs(np.random.normal(loc=0.9, scale=0.2))
                start_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.009, 0.096, 0.200, 0.310, 0.385])
                destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.438, 0.545, 0.005, 0.012, 0.000])
                while start_floor == destination_floor:
                    destination_floor = np.random.choice([0, 1, 2, 3, 4], 1, p=[0.438, 0.545, 0.005, 0.012, 0.000])

            passenger = Passenger(self.passenger_count + 1, start_floor.flat[0], destination_floor.flat[0],self.env.now, inter_arrival=inter_arrival)
            self.passenger_count += 1
            self.env.process(self.handle_passenger(passenger))
            yield self.env.timeout(abs(inter_arrival))

    def handle_passenger(self, passenger):
        passenger.arrival_time = self.env.now
        # Use the floor resource to simulate a waiting queue.
        with self.system.floor_resources[passenger.start_floor].request() as req:
            yield req
            call_time = self.env.now
            self.system.add_call(passenger)
            self.system.notify_new_passenger()  

            boarded = False
            # Loop until the passenger boards an elevator.
            while not boarded:
                for elevator in self.system.elevators:
                    if (
                        elevator.current_floor == passenger.start_floor
                        and elevator.door_open
                    ):
                        if elevator.board(passenger):
                            passenger.boarding_time = self.env.now
                            self.system.waiting_times.append(
                                passenger.boarding_time - call_time
                            )
                            wait_t = passenger.boarding_time - passenger.arrival_time
                            self.wait_dict['Wait Times'].append(wait_t)
                            self.wait_dict['Time Stamp'].append(self.env.now)
                            self.wait_dict['Start_Floor'].append(passenger.start_floor.flat[0])
                            boarded = True
                            break
                if not boarded:
                    yield self.env.timeout(0.1)
        # Wait for the passenger to exit at the destination.
        while passenger.elevator_id is not None:
            for elevator in self.system.elevators:
                if (
                    elevator.id == passenger.elevator_id
                    and elevator.current_floor == passenger.destination_floor
                    and elevator.door_open
                ):
                    if elevator.exit(passenger):
                        passenger.exit_time = self.env.now
                        self.system.transit_times.append(
                            passenger.exit_time - passenger.boarding_time
                        )
                        transit_t = passenger.exit_time - passenger.boarding_time
                        self.transit_dict['Transit Times'].append(transit_t)
                        self.transit_dict['Time Stamp'].append(self.env.now)
                        self.transit_dict['Start_Floor'].append(passenger.start_floor)
                        passenger.elevator_id = None  # Clear current elevator.
                        self.completed_passengers.append(passenger)
                        break
            yield self.env.timeout(0.1)

    def run(self):
        self.env.process(self.generate_passengers())
        self.env.run(until = SIMULATION_TIME)
        self.analyze_results()

    def analyze_results(self):
        completed = [p for p in self.completed_passengers if p.exit_time is not None]
        if not completed:
            print("No passengers completed their journey")
            return

        completed.sort(key=lambda p: p.exit_time)
        print("\nSimulation Detailed Results:")
        for p in completed:
            # Convert simulation seconds to a time-of-day string (HH:MM:SS).
            boarding_time_seconds = round(p.boarding_time * 60)  #
            exit_time_seconds = round(p.exit_time * 60)

            boarding_time_of_day = str(timedelta(seconds=boarding_time_seconds)).split('.')[0]
            exit_time_of_day = str(timedelta(seconds=exit_time_seconds)).split('.')[0]
            print(
                f"Passenger {p.passenger_id} (from Floor {p.start_floor} to {p.destination_floor}) "
                f"boarded at {boarding_time_of_day} and exited at {exit_time_of_day} via Elevator {p.used_elevator}"
            )


        usage_stats_df = pd.DataFrame(
            [
                {
                    "interval": interval,
                    "elevator_id": eid,
                    "action": action,
                    "count": count,
                }
                for interval, data in self.system.usage_stats.items()
                for (eid, action), count in data.items()
            ]
        )

        # Group board/exit by interval
        grouped_df = (
            usage_stats_df.groupby(["interval", "action"])["count"].sum().unstack()
        )
        full_intervals = np.round(np.arange(0, 24.25, 0.25), 2)
        grouped_df = grouped_df.reindex(full_intervals, fill_value=0)
        occupancy_records = []
        for elevator in self.system.elevators:
            elevator_id = elevator.id
            interval_occ = defaultdict(list)
            for t, occ in elevator.occupancy_over_time:
                interval = round((t // INTERVAL) * 0.25, 2)
                interval_occ[interval].append(occ)
            for interval, values in interval_occ.items():
                avg_occ = np.mean(values)
                occupancy_records.append(
                    {"interval": interval, f"occupancy_elevator_{elevator_id}": avg_occ}
                )

        occupancy_df = pd.DataFrame(occupancy_records)
        occupancy_df = occupancy_df.groupby("interval").first().reset_index()
        merged_df = (
            grouped_df.reset_index()
            .merge(occupancy_df, on="interval", how="outer")
            .set_index("interval")
        )
        merged_df = merged_df.sort_index()

        print("\nUsage Stats (per 15-minute interval, including all intervals):")
        print(merged_df)

        wait_times = [p.boarding_time - p.arrival_time for p in completed]
        travel_times = [p.exit_time - p.boarding_time for p in completed]

        print(f"\nTotal passengers served: {len(completed)}")
        print(f"Average wait time: {np.mean(wait_times):.2f} minutes")
        print(f"Max wait time: {max(wait_times):.2f} minutes")
        print(f"Average transit time: {np.mean(travel_times):.2f} minutes")

        for elevator in self.system.elevators:
            occ = [occ for t, occ in elevator.occupancy_over_time]
            avg_occ = np.mean(occ)
            print(
                f"Elevator {elevator.id} average occupancy: {avg_occ:.2f}/{ELEVATOR_CAPACITY}"
            )

        print("\nSkipped Passengers by Floor (due to full elevators):")
        for floor in range(NUM_FLOORS):
            print(f"  Floor {floor}: {self.system.skipped_tracker[floor]} skipped")


        df_wait_by_floor = pd.DataFrame(self.wait_dict)
        df_wait_by_floor = df_wait_by_floor.groupby('Start_Floor')['Wait Times'].mean()
        print('Average Wait Time by Floor in Minutes')
        print(df_wait_by_floor)

        df_times = pd.DataFrame(self.wait_dict)
        df_times['Hour'] = df_times['Time Stamp'] // 60
        df_grouped = df_times.groupby('Hour')['Wait Times'].mean()
        plt.bar(df_grouped.index, df_grouped.values)  # Bar plot here
        plt.xlabel('Hour')
        plt.ylabel('Average Wait Time')
        plt.title('Average Wait Time per Hour')
        plt.show()

        df_transit_by_floor = pd.DataFrame(self.transit_dict)
        df_transit_by_floor = df_transit_by_floor.groupby('Start_Floor')['Transit Times'].mean()
        print('Average Transit Time by Floor in Minutes')
        print(df_transit_by_floor)

        df_transits = pd.DataFrame(self.transit_dict)
        df_transits['Hour'] = df_transits['Time Stamp'] // 60
        df_grouped = df_transits.groupby('Hour')['Transit Times'].mean()
        plt.bar(df_grouped.index, df_grouped.values)  # Bar plot here
        plt.xlabel('Hour')
        plt.ylabel('Average Transit Time')
        plt.title('Average Transit Time per Hour')
        plt.show()


if __name__ == '__main__':


    # Run simulation with 2,3,4 elevators
    for num_elevators in [2,3,4]:
        print("\n" + "=" * 40)
        print(f"Running simulation with {num_elevators} elevators")
        env = simpy.Environment()
        simulation = BuildingSimulation(env, num_elevators)
        simulation.run()
        total_cost = num_elevators * ELEVATOR_COST
        print(f"\nTotal Cost for {num_elevators} Elevators: ${total_cost}")