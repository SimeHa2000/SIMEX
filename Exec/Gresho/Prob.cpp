
#include <AMReX_BLassert.H>
#include <AMReX_Extension.H>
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


Real get_u_theta(Real r)
{
    AMREX_ASSERT(r >= 0);
    return (0 <= r && r < 0.2) ? 5 * r : ((r < 0.4) ? 2 - 5 * r : 0);
}

Real get_p(Real r, Real p_0)
{
    return (0 <= r && r < 0.2)
               ? p_0 + (Real)25 / 2 * r * r
               : ((r < 0.4) ? p_0 + (Real)25 / 2 * r * r
                                  + 4 * (1 - 5 * r - log(0.2) + log(r))
                            : p_0 - 2 + 4 * log(2));
}

Real get_theta(Real x, Real y)
{
    return std::atan2(y, x);
}

Real get_r(Real x, Real y) 
{ 
    return sqrt(x * x + y * y); 
}

Real get_u_x(Real u_theta, Real theta) 
{ 
    return -u_theta * sin(theta); 
}

Real get_u_y(Real u_theta, Real theta) 
{ 
    return u_theta * cos(theta); 
}


void initdata(MultiFab& S_tmp, const Geometry& geom, Real Gamma){

    const GpuArray<Real, AMREX_SPACEDIM> dx = geom.CellSizeArray();
    const GpuArray<Real, AMREX_SPACEDIM> prob_lo = geom.ProbLoArray();
    const GpuArray<Real, AMREX_SPACEDIM> prob_hi = geom.ProbHiArray();

    Real rho = 1.0;
    Real M; // Mach number

    ParmParse pp("init");
    pp.get("rho", rho);
    pp.get("MachNumber", M);

    Real p_0 = rho/(Gamma * M * M);

    for (MFIter mfi(S_tmp); mfi.isValid(); ++mfi)
    {
        const Box& box = mfi.validbox();
        const Array4<Real>& consArr = S_tmp.array(mfi);

        ParallelFor(box, [=] ( int i, int j, int k) noexcept
        {
    
            Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
            Real y = prob_lo[1] + (j + Real(0.5)) * dx[1];
            
            Real r     = get_r(x, y);
            Real theta = get_theta(x, y);
            Real u_theta = get_u_theta(r);
            Real u_x     = get_u_x(u_theta, theta);
            Real u_y     = get_u_y(u_theta, theta);
            Real p       = get_p(r, p_0);

            GpuArray<Real,  AmrLevelAdv::NUM_STATE> prims{ rho,
                AMREX_D_DECL(u_x, u_y, 0),
                p};
            
            GpuArray<Real,  AmrLevelAdv::NUM_STATE> cons = primsToCons(prims, Gamma);

            for(int n = 0; n < AmrLevelAdv::NUM_STATE; ++n)
            {
                consArr(i,j,k,n) = cons[n];    
            }
        });
        
    }

}

