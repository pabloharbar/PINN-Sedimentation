import torch


class SedimentationPhysics:
    def __init__(self, params):
        self.params = params

        # Physical parameters
        self.rho_f = params.get("rho_f", 891.4)  # kg/m³
        self.rho_s = params.get("rho_s", 2709.0)  # kg/m³
        self.M = params.get("M", 30.13)  # Pa.s^n
        self.n = params.get("n", 0.21)
        self.d_p = params.get("d_p", 40.8e-6)  # m
        self.phi = params.get("phi", 0.8)  # sphericity
        self.phi_max = params.get("phi_max", 0.2)
        self.phi_ref = params.get("phi_ref", 0.145)
        self.g = params.get("g", 9.81)  # m/s²

        # Constitutive parameters
        self.k0 = params.get("k0", 47.6)
        self.Lambda = params.get("Lambda", 0.62)
        self.beta = params.get("beta", 0.05)
        self.P_ref = params.get("P_ref", 63.64)  # Pa

        # Numerical stability parameters
        self.eps = 1e-8

    def sphericity_function(self, phi):
        """Sphericity function from Laruccia (1990)"""
        return -3.45 * phi**2 + 5.25 * phi - 1.41

    def permeability(self, phi_s):
        """Permeability function"""
        phi_s_clamped = torch.clamp(phi_s, self.eps, self.phi_max - self.eps)
        ratio = self.phi_max / phi_s_clamped - 1
        ratio = torch.clamp(ratio, self.eps, 100.0)
        return self.k0 * self.d_p * 2 * ratio * self.Lambda

    def solid_pressure(self, phi_s):
        """Solid pressure"""
        phi_s_clamped = torch.clamp(phi_s, self.eps, self.phi_max - self.eps)
        exponent = -self.beta * (1 / phi_s_clamped - 1 / self.phi_ref)
        exponent = torch.clamp(exponent, -50.0, 50.0)
        return self.P_ref * torch.exp(exponent)

    def physics_residual(self, z, t, phi_s, dphi_dt, dphi_dz, d2phi_dz2):
        """Compute physics residual for the sedimentation equation"""
        # Solid velocity approximation
        v_s = torch.ones_like(phi_s) * 1e-6
        # v_s = torch.ones_like(phi_s) * 1e-6

        # Continuity equation residual
        residual = dphi_dt + v_s * dphi_dz

        return residual
