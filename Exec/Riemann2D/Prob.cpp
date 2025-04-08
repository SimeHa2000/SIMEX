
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

    Real rhoL, uL, vL, pL, rhoR, uR, vR, pR, discAx;
    
        ParmParse pp("init");
        pp.get("discontinuityAxis", discAx);

        pp.get("rhoL", rhoL);
        pp.get("uL", uL);
        pp.get("vL", vL);
        pp.get("pL", pL);

        pp.get("rhoR", rhoR);
        pp.get("uR", uR);
        pp.get("vR", vR);
        pp.get("pR", pR);

        GpuArray<Real,  AmrLevelAdv::NUM_STATE> primsL{ rhoL,
            AMREX_D_DECL(uL, vL, 0),
            pL };

        GpuArray<Real,  AmrLevelAdv::NUM_STATE> primsR{ rhoR,
            AMREX_D_DECL(uR, vL, 0),
            pR };

        GpuArray<Real,  AmrLevelAdv::NUM_STATE> consL = primsToCons(primsL, Gamma);
        GpuArray<Real,  AmrLevelAdv::NUM_STATE> consR = primsToCons(primsR, Gamma);

    for (MFIter mfi(S_tmp); mfi.isValid(); ++mfi)
    {
        const Box& box = mfi.validbox();
        const Array4<Real>& consArr = S_tmp.array(mfi);

        if(discAx == 0){

            ParallelFor(box, [=] ( int i, int j, int k) noexcept
            {
                const Real x_mid = (prob_lo[0] + prob_hi[0]) * 0.5;
                Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
                
                for(int n = 0; n < AmrLevelAdv::NUM_STATE; ++n)
                {
                    if (x < 0.5)
                    {
                        consArr(i,j,k,n) = consL[n];
                    }
                    else
                    {
                        consArr(i,j,k,n) = consR[n];
                    }
                }
            });
        }

        else if(discAx == 1){

            ParallelFor(box, [=] ( int i, int j, int k) noexcept
            {
                const Real y_mid = (prob_lo[1] + prob_hi[1]) * 0.5;
                Real y = prob_lo[1] + (j + Real(0.5)) * dx[1];
                
                for(int n = 0; n < AmrLevelAdv::NUM_STATE; ++n)
                {
                    if (y < y_mid)
                    {
                        consArr(i,j,k,n) = consL[n];
                    }
                    else
                    {
                        consArr(i,j,k,n) = consR[n];
                    }
                }
            });
        }

        else if(discAx == 2){

            ParallelFor(box, [=] ( int i, int j, int k) noexcept
            {
                const Real x_mid = (prob_lo[0] + prob_hi[0]) * 0.5;
                const Real y_mid = (prob_lo[1] + prob_hi[1]) * 0.5;
            
                Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
                Real y = prob_lo[1] + (j + Real(0.5)) * dx[1];

                for(int n = 0; n < AmrLevelAdv::NUM_STATE; ++n)
                {
                    if (x < y)
                    {
                        consArr(i,j,k,n) = consL[n];
                    }
                    else
                    {
                        consArr(i,j,k,n) = consR[n];
                    }
                }

                
            });
        }
        else{
            amrex::Abort("Invalid axis for discontinuity");
        }
        
        // Populate MultiFab data
    }

}

