#ifndef Euler_H_
#define Euler_H_

#include "AmrLevelAdv.H"
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>

amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE>
ConsToPrim(const amrex::Array4<const amrex::Real> &cons, amrex::Real Gamma, int i, int j,
           int k);

amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE>
ConsToPrim(const amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &cons,
           amrex::Real                                                 Gamma);

amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE>
primsToCons(const amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &prims,
            amrex::Real                                                 Gamma);

template <int dir>
amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE>
getEulerFlux(amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &cons,
             amrex::Real                                           Gamma);

amrex::Real getMaxWaveSpeed(const amrex::MultiFab &S_new, const amrex::Real Gamma);

amrex::Real getMaxIMEXSpeed(const amrex::MultiFab &S_new, const amrex::Real Gamma);

template <int dir>
amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE>
getExplicitIMEXFlux(amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> &cons,
                    amrex::Real                                           Gamma);

amrex::Real getTemperature(const amrex::Real rho, amrex::Real pressure, amrex::Real gasConstant);
amrex::Real getTemperature(const amrex::Array4<const amrex::Real> &cons, int i, int j, int k, amrex::Real Gamma, amrex::Real gasConstant);

#endif