"""Public calibration of the simulated B601-RS pair on the RoboLab table."""

from mrrobo.rigd.geometry import Layout

# RoboLab's 70 x 100 cm table ends just short of the robots. Continue its
# surface toward the operator, leaving the task frame and object poses intact.
TABLE_Z = 0.003
TABLE_FRONT = 0.030
TABLE_JOIN = 0.198
TABLE_BACK = 0.898
TABLE_WIDTH = 1.0
BASE_INSET = 0.14
ARM_SPACING = 0.60
BASE_X = TABLE_FRONT + BASE_INSET
# Half-extents in x and y of a forward-facing RS mounting plate.
FOOT_HALF_X = 0.070
FOOT_HALF_Y = 0.100


class TableMount(Layout):
    """Simulation fixture. The last point is the physical end of the fingers.

    Preserve the full capsule for arm collisions. At the table the wrist needs
    its radius of clearance, but the fingertips need to reach the surface.
    """

    # Longitudinal edges and transverse span for the WebXR table model.
    table_edges = (TABLE_FRONT, TABLE_JOIN, TABLE_BACK, TABLE_WIDTH)

    def table_collision(self, link, a, b, radius):
        if link == 5:
            return a[2] < TABLE_Z + radius or b[2] < self.low[2]
        return min(a[2], b[2]) < TABLE_Z + radius


LAYOUT = TableMount(
    bases=((BASE_X, ARM_SPACING / 2, TABLE_Z), (BASE_X, -ARM_SPACING / 2, TABLE_Z)),
    yaw=(0.0, 0.0),
    # Fold the elbows back to keep the parked hands clear of the overhead view.
    rest=(0, 0.35, 1.55, -1.26, 0, 0, 0.8),
    low=(0.02, -0.72, TABLE_Z),
    high=(0.88, 0.72, 0.75),
)
VIEWS = ("top", "left", "right")
CAMERAS = (
    ((0.545, 0, 1.50), (0.545, 0, 0), (1, 0, 0)),
    ((1.25, 0.85, 0.86), (0.48, 0, 0.10), (0, 0, 1)),
    ((1.25, -0.85, 0.86), (0.48, 0, 0.10), (0, 0, 1)),
)
