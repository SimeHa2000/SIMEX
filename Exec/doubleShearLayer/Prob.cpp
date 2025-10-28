
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PlotFileUtil.H>
#include <cmath>

#include "AmrLevelAdv.H"
#include "Prob.H"
#include "System/Euler.H"

/**
 * Initialize Data on Multifab for 1D Riemann problems
 *
 * \param S_tmp Pointer to Multifab where data is to be initialized.
 * \param geom Pointer to Multifab's geometry data.
 *
 */

using namespace amrex;

void initdata(MultiFab& S_tmp, const Geometry& geom, Real Gamma){

    const GpuArray<Real, AMREX_SPACEDIM> dx = geom.CellSizeArray();
    const GpuArray<Real, AMREX_SPACEDIM> prob_lo = geom.ProbLoArray();
    const GpuArray<Real, AMREX_SPACEDIM> prob_hi = geom.ProbHiArray();

    Real rho0, u0_top, u0_bottom, v0, p0;
    
        ParmParse pp("init");
        pp.get("rho0", rho0);
        pp.get("u0_top", u0_top);
        pp.get("u0_bottom", u0_bottom);
        pp.get("v0", v0);
        pp.get("p0", p0);

        Real densHat = 30.0;
        Real smallDel = 0.05;


    for (MFIter mfi(S_tmp); mfi.isValid(); ++mfi)
    {
        const Box& box = mfi.validbox();
        const Array4<Real>& consArr = S_tmp.array(mfi);
        
        // Populate MultiFab data
        ParallelFor(box, [=] ( int i, int j, int k) noexcept
        {
            const Real x_mid = (prob_lo[0] + prob_hi[0]) * 0.5;
            Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
            Real y = prob_lo[1] + (j + Real(0.5)) * dx[1];

            consArr(i,j,k,0) = rho0;

            if (y <= 0.5)
            {
                consArr(i,j,k,1) = tanh(densHat * (y-0.25))*rho0; // Momentum in x-direction
            }
            else
            {   
                consArr(i,j,k,1) = tanh(densHat * (0.75-y))*rho0; // Momentum in x-direction 
            }

            consArr(i,j,k,2) = smallDel*sin(2*x*M_PI) * rho0; // Momentum in y-direction
            consArr(i,j,k,3) = p0/(Gamma - 1.0) + 0.5*(consArr(i,j,k,1)*consArr(i,j,k,1) + consArr(i,j,k,2)*consArr(i,j,k,2))/consArr(i,j,k,0); // Energy

        });
    }

}

