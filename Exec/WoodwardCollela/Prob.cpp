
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

    Real rhoL, uL, pL, rhoR, uR, pR, rhoM, uM, pM, x1, x2;
    
        ParmParse pp("init");
        pp.get("rhoL", rhoL);
        pp.get("uL", uL);
        pp.get("pL", pL);

        pp.get("rhoM", rhoM);
        pp.get("uM", uM);
        pp.get("pM", pM);

        pp.get("rhoR", rhoR);
        pp.get("uR", uR);
        pp.get("pR", pR);

        pp.get("x1", x1);
        pp.get("x2", x2);

        GpuArray<Real,  AmrLevelAdv::NUM_STATE> primsL{ rhoL,
            AMREX_D_DECL(uL, 0, 0),
            pL };
        
        GpuArray<Real,  AmrLevelAdv::NUM_STATE> primsM{ rhoM,
            AMREX_D_DECL(uM, 0, 0),
            pM };
        
        GpuArray<Real,  AmrLevelAdv::NUM_STATE> primsR{ rhoR,
            AMREX_D_DECL(uR, 0, 0),
            pR };


        GpuArray<Real,  AmrLevelAdv::NUM_STATE> consL = primsToCons(primsL, Gamma);
        GpuArray<Real,  AmrLevelAdv::NUM_STATE> consM = primsToCons(primsM, Gamma);
        GpuArray<Real,  AmrLevelAdv::NUM_STATE> consR = primsToCons(primsR, Gamma);

    for (MFIter mfi(S_tmp); mfi.isValid(); ++mfi)
    {
        const Box& box = mfi.validbox();
        const Array4<Real>& consArr = S_tmp.array(mfi);
        
        // Populate MultiFab data
        ParallelFor(box, [=] ( int i, int j, int k) noexcept
        {
            Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
            
            for(int n = 0; n < AmrLevelAdv::NUM_STATE; ++n)
            {
                if (x < x1)
                {
                    consArr(i,j,k,n) = consL[n];
                }
                else if (x >= x1 && x < x2)
                {
                    consArr(i,j,k,n) = consM[n];
                }
                else
                {
                    consArr(i,j,k,n) = consR[n];
                }
            }
        });
    }

}

