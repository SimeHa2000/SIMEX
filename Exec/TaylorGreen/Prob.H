#ifndef PROB_H_
#define PROB_H_

#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PlotFileUtil.H>
#include <cmath>
#include <AMReX_Gpu.H>
#include "AmrLevelAdv.H"

#include "Prob.H"

using namespace amrex;

Real u_theta(Real r);
Real p(Real r, Real p_0);
Real theta(Real x, Real y);
Real r(Real x, Real y);
Real u_x(Real u_theta, Real theta);
Real u_y(Real u_theta, Real theta);

void initdata_timedependent(amrex::MultiFab& S_tmp, const amrex::Geometry& geom, amrex::Real Gamma, amrex::Real time);

#endif
