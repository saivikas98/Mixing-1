from dataclasses import asdict, dataclass
import json
import math
from typing import Literal


@dataclass(frozen=True)
class BottomMixerVesselParams:
    # Vessel (meters)
    T: float = 0.68
    H: float = 0.88
    bottom_type: Literal["elliptical", "flat"] = "elliptical"

    # Bottom-Mount Magnetic Mixer (NovAseptic® GMP style — meters / degrees)
    # Default: off-center on -X side (-0.140 m @ 0 deg) opposite to the high-shear mixer (+0.185 m @ 0 deg)
    enable_mag: bool = True
    mag_model_name: str = "GMP 500 (GM5)"
    mag_blade_style: Literal["swept_hydrofoil", "flat_pitched"] = "swept_hydrofoil"
    mag_radial_offset: float = -0.140   # Signed radial offset [m] (- puts it on opposite side)
    mag_angle_deg: float = 0.0          # Signed angular position [deg] (-360 to +360)
    mag_D: float = 0.142                # Mixing head outer diameter A [m]
    mag_h_head: float = 0.071           # Mixing head total height B [m]
    mag_d_hub: float = 0.056            # Stepped magnet housing base OD C [m]
    mag_n_blades: int = 4
    mag_blade_angle_deg: float = 32.0
    mag_t_blade: float = 0.0035
    mag_clearance: float = 0.008        # Gap between tank plate top and rotor hub bottom [m]
    mag_base_d: float = 0.090           # Welded tank plate OD [m]
    mag_base_h: float = 0.010           # Tank plate protrusion into fluid [m]
    mag_rpm: float = 300.0

    # Bottom-Mount High-Shear Rotor-Stator Mixer (IKA ULTRA-TURRAX® UTE 115 default)
    enable_hs: bool = True
    hs_model_name: str = "IKA UTE 115"
    hs_radial_offset: float = 0.185     # Signed radial offset [m] (+0.185 m on +X side)
    hs_angle_deg: float = 0.0           # Signed angular position [deg] (-360 to +360)
    hs_d_rotor: float = 0.096           # Inner toothed rotor OD [m]
    hs_h_rotor: float = 0.036           # Active rotor-stator tooth height [m]
    hs_n_rotor_blades: int = 12         # Number of rotor teeth/vanes
    hs_t_rotor_blade: float = 0.0035
    hs_gap: float = 0.0025              # Radial gap between rotor OD and stator ID [m]
    hs_stator_thick: float = 0.007      # Stator wall thickness (0.096 + 2*0.0025 + 2*0.007 = 0.115 m)
    hs_n_stator_slots: int = 18         # Number of stator slots
    hs_slot_ratio: float = 0.50
    hs_clearance: float = 0.045         # Rotor bottom elevation above vessel dish (neck height) [m]
    hs_base_d: float = 0.185            # Bottom mounting flange / seal housing OD [m]
    hs_base_h: float = 0.016
    hs_rpm: float = 3000.0

    # Tessellation
    lin_tol: float = 2e-4
    ang_tol: float = 0.10

    @property
    def R(self) -> float:
        return self.T / 2.0

    @property
    def dish_depth(self) -> float:
        return (self.T / 4.0) if self.bottom_type == "elliptical" else 0.0

    def mag_xy(self) -> tuple[float, float]:
        rad = math.radians(self.mag_angle_deg)
        return (self.mag_radial_offset * math.cos(rad), self.mag_radial_offset * math.sin(rad))

    def hs_xy(self) -> tuple[float, float]:
        rad = math.radians(self.hs_angle_deg)
        return (self.hs_radial_offset * math.cos(rad), self.hs_radial_offset * math.sin(rad))

    def z_dish_at_r(self, r: float) -> float:
        if self.bottom_type == "flat":
            return 0.0
        ratio = min(abs(r) / self.R, 0.9999)
        return self.dish_depth * (1.0 - math.sqrt(max(0.0, 1.0 - ratio * ratio)))

    def liquid_volume_m3(self) -> float:
        return math.pi * (self.R ** 2) * (self.H - self.dish_depth / 3.0)

    def hs_stator_od(self) -> float:
        return self.hs_d_rotor + 2.0 * (self.hs_gap + self.hs_stator_thick)

    def mag_tip_speed(self) -> float:
        return math.pi * self.mag_D * (self.mag_rpm / 60.0)

    def hs_tip_speed(self) -> float:
        return math.pi * self.hs_d_rotor * (self.hs_rpm / 60.0)

    def validate(self) -> None:
        if self.T <= 0 or self.H <= 0:
            raise ValueError("Vessel T and H must be strictly positive.")
        if self.H <= self.dish_depth + 0.10 * self.T:
            raise ValueError("Liquid height H must exceed bottom dish depth by at least 10% of T.")
        if not self.enable_mag and not self.enable_hs:
            raise ValueError("Enable at least one mixer (magnetic or high-shear).")

        if self.enable_mag:
            r_mag_outer = max(self.mag_D / 2.0, self.mag_base_d / 2.0)
            if abs(self.mag_radial_offset) + r_mag_outer >= self.R - 0.012:
                raise ValueError(
                    f"Magnetic mixer (outer radius {r_mag_outer*1000:.1f} mm at offset {self.mag_radial_offset*1000:.0f} mm) "
                    f"exceeds vessel radius (R={self.R*1000:.0f} mm). Increase vessel diameter T or reduce |offset|."
                )
            if self.mag_d_hub >= 0.72 * self.mag_D:
                raise ValueError("Magnetic hub diameter must be smaller than 72% of impeller diameter.")
            if self.mag_h_head <= 0.015:
                raise ValueError("Magnetic mixing head height must be > 15 mm.")

        if self.enable_hs:
            r_hs_out = max(self.hs_stator_od() / 2.0, self.hs_base_d / 2.0)
            if abs(self.hs_radial_offset) + r_hs_out >= self.R - 0.012:
                raise ValueError(
                    f"High-shear assembly (outer radius {r_hs_out*1000:.1f} mm at offset "
                    f"{self.hs_radial_offset*1000:.0f} mm) exceeds vessel radius (R={self.R*1000:.0f} mm)."
                )
            if self.hs_gap < 0.0012:
                raise ValueError("High-shear rotor-stator gap must be >= 1.2 mm for snappyHexMesh MRF.")
            if self.hs_clearance <= self.hs_base_h + 0.004:
                raise ValueError("High-shear rotor clearance must exceed mounting flange height by >= 4 mm.")

        if self.enable_mag and self.enable_hs:
            mx, my = self.mag_xy()
            hx, hy = self.hs_xy()
            dist = math.hypot(mx - hx, my - hy)
            min_sep = (self.mag_D / 2.0) + (self.hs_stator_od() / 2.0) + 0.012
            if dist < min_sep:
                raise ValueError(
                    f"Magnetic and high-shear mixers overlap or are too close (center distance {dist*1000:.1f} mm "
                    f"< required {min_sep*1000:.1f} mm). Place them on opposite sides (e.g., -140 mm vs +185 mm) "
                    f"or increase angular separation."
                )

    def cache_key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

