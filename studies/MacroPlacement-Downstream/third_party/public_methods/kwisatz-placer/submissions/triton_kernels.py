# June research snapshot and public release adaptation; see NOTICE and provenance.csv.


from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

try:
    import triton                                                          
    import triton.language as tl                                           
    _HAS_TRITON = True
except ImportError:                                                        
    triton = None                                                          
    tl = None                                                              
    _HAS_TRITON = False

import os as _os
_TRITON_DISABLED_BY_ENV = _os.environ.get("KWISATZ_DISABLE_TRITON", "0") == "1"
_TRITON_KERNELS_READY = {
    "wa_wirelength":    not _TRITON_DISABLED_BY_ENV,
    "density_scatter":  not _TRITON_DISABLED_BY_ENV,
    "route_demand":     not _TRITON_DISABLED_BY_ENV,
}

def _use_triton(x: torch.Tensor, kernel: str) -> bool:

    return _HAS_TRITON and x.is_cuda and _TRITON_KERNELS_READY.get(kernel, False)

def batched_wa_wirelength_reference(
    pos: torch.Tensor,           
    N: int,
    pin_mac: torch.Tensor,       
    pin_net: torch.Tensor,       
    pin_offset: torch.Tensor,    
    fix_xy: torch.Tensor,        
    fix_net: torch.Tensor,       
    num_nets: int,
    net_weight: torch.Tensor,    
    gamma: torch.Tensor,         
) -> torch.Tensor:

    B = pos.shape[0]
    px = pos[:, :N]
    py = pos[:, N:]
    mpx = px[:, pin_mac] + pin_offset[:, 0]
    mpy = py[:, pin_mac] + pin_offset[:, 1]
    if fix_xy.shape[0] > 0:
        fx = fix_xy[:, 0].unsqueeze(0).expand(B, -1)
        fy = fix_xy[:, 1].unsqueeze(0).expand(B, -1)
        apx = torch.cat([mpx, fx], 1)
        apy = torch.cat([mpy, fy], 1)
        anet = torch.cat([pin_net, fix_net])
    else:
        apx, apy, anet = mpx, mpy, pin_net
    net_exp = anet.unsqueeze(0).expand(B, -1)

    def _dim(c: torch.Tensor) -> torch.Tensor:

        with torch.no_grad():
            s = torch.zeros(B, num_nets, device=c.device, dtype=c.dtype)
            n = torch.zeros_like(s)
            ones = torch.ones_like(c)
            s.scatter_add_(1, net_exp, c)
            n.scatter_add_(1, net_exp, ones)
            shift = s.div_(n.clamp_(min=1)).gather(1, net_exp)
        cx = c - shift
        g = gamma
        if isinstance(g, torch.Tensor) and g.dim() == 1:
            g = g.unsqueeze(1)
        ig = 1.0 / g
        ep = torch.exp(cx * ig)
        en = torch.exp(-cx * ig)
        z = torch.zeros(B, num_nets, device=c.device, dtype=c.dtype)
        sep = z.scatter_add(1, net_exp, ep)
        sen = z.scatter_add(1, net_exp, en)
        sxep = z.scatter_add(1, net_exp, c * ep)
        sxen = z.scatter_add(1, net_exp, c * en)
        eps = 1e-6
        return (net_weight * (sxep / (sep + eps) - sxen / (sen + eps))).sum(1)

    return _dim(apx) + _dim(apy)

if _HAS_TRITON:                                                            

    @triton.jit                                                            
    def _wa_wl_forward_kernel(
        pin_coord_ptr,         
        net_pin_start_ptr,     
        net_pin_idx_ptr,       
        net_weight_ptr,        
        gamma_ptr,             

        wl_out_ptr,            
        S_out_ptr,             
        T_out_ptr,             
        A_out_ptr,             
        B_out_ptr,             
        shift_out_ptr,         
        num_nets,
        P_total,
        BLOCK_PINS: tl.constexpr,
    ):

        net_id = tl.program_id(0)
        batch_id = tl.program_id(1)
        if net_id >= num_nets:
            return

        row_start = tl.load(net_pin_start_ptr + net_id)
        row_end   = tl.load(net_pin_start_ptr + net_id + 1)
        n_pins = row_end - row_start
        if n_pins <= 0:
            tl.store(wl_out_ptr + batch_id * num_nets + net_id, 0.0)
            tl.store(S_out_ptr  + batch_id * num_nets + net_id, 0.0)
            tl.store(T_out_ptr  + batch_id * num_nets + net_id, 0.0)
            tl.store(A_out_ptr  + batch_id * num_nets + net_id, 0.0)
            tl.store(B_out_ptr  + batch_id * num_nets + net_id, 0.0)
            tl.store(shift_out_ptr + batch_id * num_nets + net_id, 0.0)
            return

        gamma = tl.load(gamma_ptr + batch_id)
        ig = 1.0 / gamma

        sum_c = 0.0
        cnt = 0.0
        for off in tl.range(0, n_pins, BLOCK_PINS):
            idx = off + tl.arange(0, BLOCK_PINS)
            mask = idx < n_pins
            pin_global = tl.load(net_pin_idx_ptr + row_start + idx, mask=mask, other=0)
            c = tl.load(pin_coord_ptr + batch_id * P_total + pin_global, mask=mask, other=0.0)
            sum_c += tl.sum(tl.where(mask, c, 0.0))
            cnt   += tl.sum(tl.where(mask, 1.0, 0.0))
        shift = sum_c / cnt

        S = 0.0
        T = 0.0
        A = 0.0
        Bv = 0.0
        for off in tl.range(0, n_pins, BLOCK_PINS):
            idx = off + tl.arange(0, BLOCK_PINS)
            mask = idx < n_pins
            pin_global = tl.load(net_pin_idx_ptr + row_start + idx, mask=mask, other=0)
            c = tl.load(pin_coord_ptr + batch_id * P_total + pin_global, mask=mask, other=0.0)
            cx = c - shift
            ep = tl.exp(cx * ig)
            en = tl.exp(-cx * ig)
            ep = tl.where(mask, ep, 0.0)
            en = tl.where(mask, en, 0.0)
            S += tl.sum(ep)
            T += tl.sum(en)
            A += tl.sum(c * ep)
            Bv += tl.sum(c * en)

        eps = 1e-6
        w = tl.load(net_weight_ptr + net_id)
        wl = w * (A / (S + eps) - Bv / (T + eps))

        out_off = batch_id * num_nets + net_id
        tl.store(wl_out_ptr   + out_off, wl)
        tl.store(S_out_ptr    + out_off, S)
        tl.store(T_out_ptr    + out_off, T)
        tl.store(A_out_ptr    + out_off, A)
        tl.store(B_out_ptr    + out_off, Bv)
        tl.store(shift_out_ptr + out_off, shift)

    @triton.jit                                                            
    def _wa_wl_backward_kernel(
        pin_coord_ptr,         
        pin_net_ptr,           
        net_weight_ptr,        
        gamma_ptr,             
        S_ptr,                 
        T_ptr,                 
        A_ptr,                 
        Bv_ptr,                
        shift_ptr,             
        grad_out_ptr,          

        pin_grad_ptr,          
        num_nets,
        P_total,
        BLOCK: tl.constexpr,
    ):

        pid_pin = tl.program_id(0)
        batch_id = tl.program_id(1)
        pin_offsets = pid_pin * BLOCK + tl.arange(0, BLOCK)
        mask = pin_offsets < P_total

        net_idx = tl.load(pin_net_ptr + pin_offsets, mask=mask, other=0)
        c       = tl.load(pin_coord_ptr + batch_id * P_total + pin_offsets, mask=mask, other=0.0)

        S       = tl.load(S_ptr     + batch_id * num_nets + net_idx, mask=mask, other=1.0)
        T       = tl.load(T_ptr     + batch_id * num_nets + net_idx, mask=mask, other=1.0)
        A       = tl.load(A_ptr     + batch_id * num_nets + net_idx, mask=mask, other=0.0)
        Bv      = tl.load(Bv_ptr    + batch_id * num_nets + net_idx, mask=mask, other=0.0)
        shift   = tl.load(shift_ptr + batch_id * num_nets + net_idx, mask=mask, other=0.0)
        w       = tl.load(net_weight_ptr + net_idx, mask=mask, other=0.0)
        gamma   = tl.load(gamma_ptr + batch_id)
        ig      = 1.0 / gamma
        eps     = 1e-6

        cx = c - shift
        ep = tl.exp(cx * ig)
        en = tl.exp(-cx * ig)

        mp = A / (S + eps)
        mn = Bv / (T + eps)
        dS = S + eps
        dT = T + eps

        c_over_g  = c  * ig
        mp_over_g = mp * ig
        mn_over_g = mn * ig
        grad_pin = w * (
              ep / dS * (1.0 + c_over_g - mp_over_g)
            - en / dT * (1.0 - c_over_g + mn_over_g)
        )

        gout = tl.load(grad_out_ptr + batch_id)
        grad_pin = grad_pin * gout

        tl.store(pin_grad_ptr + batch_id * P_total + pin_offsets, grad_pin, mask=mask)

def _build_net_csr(
    pin_net: torch.Tensor,    
    num_nets: int,
) -> Tuple[torch.Tensor, torch.Tensor]:

    device = pin_net.device
    counts = torch.zeros(num_nets, dtype=torch.int32, device=device)
    counts.scatter_add_(0, pin_net.long(), torch.ones_like(pin_net, dtype=torch.int32))
    net_pin_start = torch.zeros(num_nets + 1, dtype=torch.int32, device=device)
    net_pin_start[1:] = counts.cumsum(0)

    order = torch.argsort(pin_net.long(), stable=True).to(torch.int32)
    return net_pin_start, order

def _assemble_pin_coords(
    pos: torch.Tensor,           
    N: int,
    pin_mac: torch.Tensor,       
    pin_offset: torch.Tensor,    
    fix_xy: torch.Tensor,        
    pin_net: torch.Tensor,       
    fix_net: torch.Tensor,       
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:

    B = pos.shape[0]
    px = pos[:, :N]
    py = pos[:, N:]
    mpx = px[:, pin_mac] + pin_offset[:, 0]                  
    mpy = py[:, pin_mac] + pin_offset[:, 1]
    P_movable = mpx.shape[1]
    if fix_xy.shape[0] > 0:
        fx = fix_xy[:, 0].unsqueeze(0).expand(B, -1)          
        fy = fix_xy[:, 1].unsqueeze(0).expand(B, -1)
        pin_x = torch.cat([mpx, fx], dim=1).contiguous()
        pin_y = torch.cat([mpy, fy], dim=1).contiguous()
        combined_net = torch.cat([pin_net, fix_net]).contiguous()
    else:
        pin_x = mpx.contiguous()
        pin_y = mpy.contiguous()
        combined_net = pin_net.contiguous()
    return pin_x, pin_y, combined_net, P_movable

def _wa_wl_triton_forward(
    pin_coord: torch.Tensor,        
    net_pin_start: torch.Tensor,    
    net_pin_idx: torch.Tensor,      
    net_weight: torch.Tensor,       
    gamma: torch.Tensor,            
    num_nets: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

    B, P_total = pin_coord.shape
    device = pin_coord.device
    dtype = pin_coord.dtype
    wl_out    = torch.zeros(B, num_nets, device=device, dtype=dtype)
    S_out     = torch.zeros(B, num_nets, device=device, dtype=dtype)
    T_out     = torch.zeros(B, num_nets, device=device, dtype=dtype)
    A_out     = torch.zeros(B, num_nets, device=device, dtype=dtype)
    Bv_out    = torch.zeros(B, num_nets, device=device, dtype=dtype)
    shift_out = torch.zeros(B, num_nets, device=device, dtype=dtype)
    BLOCK_PINS = 128
    grid = (num_nets, B)
    _wa_wl_forward_kernel[grid](                                           
        pin_coord, net_pin_start, net_pin_idx, net_weight, gamma,
        wl_out, S_out, T_out, A_out, Bv_out, shift_out,
        num_nets, P_total, BLOCK_PINS=BLOCK_PINS,
    )
    return wl_out, S_out, T_out, A_out, Bv_out, shift_out

def _wa_wl_triton_backward(
    pin_coord: torch.Tensor,        
    combined_net: torch.Tensor,     
    net_weight: torch.Tensor,
    gamma: torch.Tensor,
    S: torch.Tensor, T: torch.Tensor, A: torch.Tensor, Bv: torch.Tensor,
    shift: torch.Tensor,
    grad_out_scalar: torch.Tensor,  
    num_nets: int,
) -> torch.Tensor:

    B, P_total = pin_coord.shape
    pin_grad = torch.zeros_like(pin_coord)
    BLOCK = 256

    grid_pins = (P_total + BLOCK - 1) // BLOCK
    _wa_wl_backward_kernel[(grid_pins, B)](                                
        pin_coord, combined_net, net_weight, gamma,
        S, T, A, Bv, shift, grad_out_scalar, pin_grad,
        num_nets, P_total, BLOCK=BLOCK,
    )
    return pin_grad

class _BatchedWaWirelength(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        pos: torch.Tensor,           
        N: int,
        pin_mac: torch.Tensor,
        pin_net: torch.Tensor,
        pin_offset: torch.Tensor,
        fix_xy: torch.Tensor,
        fix_net: torch.Tensor,
        num_nets: int,
        net_weight: torch.Tensor,
        gamma: torch.Tensor,         
        net_pin_start: Optional[torch.Tensor] = None,
        net_pin_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not _use_triton(pos, "wa_wirelength"):

            wl = batched_wa_wirelength_reference(
                pos, N, pin_mac, pin_net, pin_offset, fix_xy, fix_net,
                num_nets, net_weight, gamma,
            )
            ctx.save_for_backward(pos, pin_mac, pin_net, pin_offset, fix_xy,
                                  fix_net, net_weight, gamma)
            ctx.N, ctx.num_nets = N, num_nets
            ctx._triton_path = False
            return wl

        pin_x, pin_y, combined_net, P_movable = _assemble_pin_coords(
            pos, N, pin_mac, pin_offset, fix_xy, pin_net, fix_net,
        )
        if net_pin_start is None or net_pin_idx is None:
            net_pin_start, net_pin_idx = _build_net_csr(combined_net, num_nets)

        wl_x, Sx, Tx, Ax, Bxv, shx = _wa_wl_triton_forward(
            pin_x, net_pin_start, net_pin_idx, net_weight, gamma, num_nets,
        )
        wl_y, Sy, Ty, Ay, Byv, shy = _wa_wl_triton_forward(
            pin_y, net_pin_start, net_pin_idx, net_weight, gamma, num_nets,
        )
        wl = wl_x.sum(dim=1) + wl_y.sum(dim=1)                              

        ctx.save_for_backward(
            pin_x, pin_y, combined_net, net_weight, gamma,
            Sx, Tx, Ax, Bxv, shx,
            Sy, Ty, Ay, Byv, shy,
            pin_mac,
        )
        ctx.N = N
        ctx.num_nets = num_nets
        ctx.P_movable = P_movable
        ctx._triton_path = True
        return wl

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):                              
        if not ctx._triton_path:
            pos, pin_mac, pin_net, pin_offset, fix_xy, fix_net, net_weight, gamma = ctx.saved_tensors
            with torch.enable_grad():
                pos_d = pos.detach().requires_grad_(True)
                wl = batched_wa_wirelength_reference(
                    pos_d, ctx.N, pin_mac, pin_net, pin_offset, fix_xy,
                    fix_net, ctx.num_nets, net_weight, gamma,
                )
                (grad_pos,) = torch.autograd.grad(wl, pos_d, grad_outputs=grad_out)
            return (grad_pos, None, None, None, None, None, None, None, None, None, None, None)

        (pin_x, pin_y, combined_net, net_weight, gamma,
         Sx, Tx, Ax, Bxv, shx,
         Sy, Ty, Ay, Byv, shy,
         pin_mac) = ctx.saved_tensors

        grad_out = grad_out.contiguous()
        pin_grad_x = _wa_wl_triton_backward(
            pin_x, combined_net, net_weight, gamma,
            Sx, Tx, Ax, Bxv, shx, grad_out, ctx.num_nets,
        )
        pin_grad_y = _wa_wl_triton_backward(
            pin_y, combined_net, net_weight, gamma,
            Sy, Ty, Ay, Byv, shy, grad_out, ctx.num_nets,
        )

        B = pin_x.shape[0]
        P_movable = ctx.P_movable
        N = ctx.N
        device = pin_x.device
        dtype = pin_x.dtype
        grad_macro_x = torch.zeros(B, N, device=device, dtype=dtype)
        grad_macro_y = torch.zeros(B, N, device=device, dtype=dtype)
        idx = pin_mac.long().unsqueeze(0).expand(B, -1)                    
        grad_macro_x.scatter_add_(1, idx, pin_grad_x[:, :P_movable])
        grad_macro_y.scatter_add_(1, idx, pin_grad_y[:, :P_movable])
        grad_pos = torch.cat([grad_macro_x, grad_macro_y], dim=1)           
        return (grad_pos, None, None, None, None, None, None, None, None,
                None, None, None)

def batched_wa_wirelength(
    pos: torch.Tensor,
    N: int,
    pin_mac: torch.Tensor,
    pin_net: torch.Tensor,
    pin_offset: torch.Tensor,
    fix_xy: torch.Tensor,
    fix_net: torch.Tensor,
    num_nets: int,
    net_weight: torch.Tensor,
    gamma: torch.Tensor,
    net_pin_start_x: Optional[torch.Tensor] = None,
    net_pin_idx_x: Optional[torch.Tensor] = None,
) -> torch.Tensor:

    return _BatchedWaWirelength.apply(
        pos, N, pin_mac, pin_net, pin_offset, fix_xy, fix_net,
        num_nets, net_weight, gamma, net_pin_start_x, net_pin_idx_x,
    )

def batched_density_scatter_reference(
    pos: torch.Tensor,           
    N: int,
    hw: torch.Tensor,            
    hh: torch.Tensor,            
    bin_x_lo: torch.Tensor,      
    bin_x_hi: torch.Tensor,      
    bin_y_lo: torch.Tensor,      
    bin_y_hi: torch.Tensor,      
) -> torch.Tensor:

    px = pos[:, :N]                                           
    py = pos[:, N:]
    xl = (px - hw).unsqueeze(2)                               
    xh = (px + hw).unsqueeze(2)
    yl = (py - hh).unsqueeze(2)
    yh = (py + hh).unsqueeze(2)
    xov = (xh.minimum(bin_x_hi.view(1, 1, -1)) -
           xl.maximum(bin_x_lo.view(1, 1, -1))).clamp(0)      
    yov = (yh.minimum(bin_y_hi.view(1, 1, -1)) -
           yl.maximum(bin_y_lo.view(1, 1, -1))).clamp(0)      
    dmap = torch.bmm(yov.permute(0, 2, 1), xov)               
    return dmap

if _HAS_TRITON:                                                            

    @triton.jit                                                            
    def _density_scatter_forward_kernel(
        px_ptr,           
        py_ptr,           
        hw_ptr,           
        hh_ptr,           
        bin_w,            
        bin_h,            
        density_ptr,      
        N,
        gr,
        gc,
        BLOCK_R: tl.constexpr,   
        BLOCK_C: tl.constexpr,   
    ):
        macro_id = tl.program_id(0)
        batch_id = tl.program_id(1)
        if macro_id >= N:
            return

        cx = tl.load(px_ptr + batch_id * N + macro_id)
        cy = tl.load(py_ptr + batch_id * N + macro_id)
        hw = tl.load(hw_ptr + macro_id)
        hh = tl.load(hh_ptr + macro_id)

        x_lo = cx - hw
        x_hi = cx + hw
        y_lo = cy - hh
        y_hi = cy + hh

        c_lo = tl.maximum(tl.minimum((x_lo / bin_w).to(tl.int32), gc - 1), 0)
        c_hi = tl.maximum(tl.minimum(((x_hi / bin_w)).to(tl.int32), gc - 1), 0)
        r_lo = tl.maximum(tl.minimum((y_lo / bin_h).to(tl.int32), gr - 1), 0)
        r_hi = tl.maximum(tl.minimum(((y_hi / bin_h)).to(tl.int32), gr - 1), 0)

        for r in range(r_lo, r_hi + 1):
            r_bin_lo = r * bin_h
            r_bin_hi = r_bin_lo + bin_h
            yov = tl.minimum(y_hi, r_bin_hi) - tl.maximum(y_lo, r_bin_lo)
            if yov > 0.0:
                for c in range(c_lo, c_hi + 1):
                    c_bin_lo = c * bin_w
                    c_bin_hi = c_bin_lo + bin_w
                    xov = tl.minimum(x_hi, c_bin_hi) - tl.maximum(x_lo, c_bin_lo)
                    if xov > 0.0:
                        tl.atomic_add(
                            density_ptr + (batch_id * gr + r) * gc + c,
                            xov * yov,
                        )

    @triton.jit                                                            
    def _density_scatter_backward_kernel(
        px_ptr,            
        py_ptr,            
        hw_ptr,            
        hh_ptr,            
        bin_w,
        bin_h,
        grad_density_ptr,  
        grad_px_ptr,       
        grad_py_ptr,       
        N,
        gr,
        gc,
    ):
        macro_id = tl.program_id(0)
        batch_id = tl.program_id(1)
        if macro_id >= N:
            return

        cx = tl.load(px_ptr + batch_id * N + macro_id)
        cy = tl.load(py_ptr + batch_id * N + macro_id)
        hw = tl.load(hw_ptr + macro_id)
        hh = tl.load(hh_ptr + macro_id)

        x_lo = cx - hw
        x_hi = cx + hw
        y_lo = cy - hh
        y_hi = cy + hh

        c_lo = tl.maximum(tl.minimum((x_lo / bin_w).to(tl.int32), gc - 1), 0)
        c_hi = tl.maximum(tl.minimum((x_hi / bin_w).to(tl.int32), gc - 1), 0)
        r_lo = tl.maximum(tl.minimum((y_lo / bin_h).to(tl.int32), gr - 1), 0)
        r_hi = tl.maximum(tl.minimum((y_hi / bin_h).to(tl.int32), gr - 1), 0)

        gx = 0.0
        gy = 0.0
        for r in range(r_lo, r_hi + 1):
            r_bin_lo = r * bin_h
            r_bin_hi = r_bin_lo + bin_h
            yov = tl.minimum(y_hi, r_bin_hi) - tl.maximum(y_lo, r_bin_lo)

            top_active = (y_hi < r_bin_hi) and (yov > 0.0)
            bot_active = (y_lo > r_bin_lo) and (yov > 0.0)
            d_yov_dcy = (1.0 if top_active else 0.0) + (-1.0 if bot_active else 0.0)
            for c in range(c_lo, c_hi + 1):
                c_bin_lo = c * bin_w
                c_bin_hi = c_bin_lo + bin_w
                xov = tl.minimum(x_hi, c_bin_hi) - tl.maximum(x_lo, c_bin_lo)
                if xov > 0.0 and yov > 0.0:
                    right_active = (x_hi < c_bin_hi)
                    left_active  = (x_lo > c_bin_lo)
                    d_xov_dcx = (1.0 if right_active else 0.0) + (-1.0 if left_active else 0.0)
                    gd = tl.load(grad_density_ptr + (batch_id * gr + r) * gc + c)
                    gx += gd * d_xov_dcx * yov
                    gy += gd * xov * d_yov_dcy

        tl.atomic_add(grad_px_ptr + batch_id * N + macro_id, gx)
        tl.atomic_add(grad_py_ptr + batch_id * N + macro_id, gy)

def _density_triton_forward(
    px: torch.Tensor,                
    py: torch.Tensor,
    hw: torch.Tensor,                
    hh: torch.Tensor,
    bin_w: float,
    bin_h: float,
    gr: int,
    gc: int,
) -> torch.Tensor:

    B, N = px.shape
    device = px.device
    dtype = px.dtype
    dmap = torch.zeros(B, gr, gc, device=device, dtype=dtype)
    grid = (N, B)
    _density_scatter_forward_kernel[grid](                                  
        px.contiguous(), py.contiguous(), hw.contiguous(), hh.contiguous(),
        float(bin_w), float(bin_h),
        dmap, N, gr, gc,
        BLOCK_R=4, BLOCK_C=4,
    )
    return dmap

def _density_triton_backward(
    px: torch.Tensor,
    py: torch.Tensor,
    hw: torch.Tensor,
    hh: torch.Tensor,
    bin_w: float,
    bin_h: float,
    grad_dmap: torch.Tensor,         
    gr: int,
    gc: int,
) -> Tuple[torch.Tensor, torch.Tensor]:

    B, N = px.shape
    device = px.device
    dtype = px.dtype
    grad_px = torch.zeros(B, N, device=device, dtype=dtype)
    grad_py = torch.zeros(B, N, device=device, dtype=dtype)
    grid = (N, B)
    _density_scatter_backward_kernel[grid](                                 
        px.contiguous(), py.contiguous(), hw.contiguous(), hh.contiguous(),
        float(bin_w), float(bin_h),
        grad_dmap.contiguous(), grad_px, grad_py, N, gr, gc,
    )
    return grad_px, grad_py

class _BatchedDensityScatter(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        pos: torch.Tensor,           
        N: int,
        hw: torch.Tensor,
        hh: torch.Tensor,
        bin_x_lo: torch.Tensor,
        bin_x_hi: torch.Tensor,
        bin_y_lo: torch.Tensor,
        bin_y_hi: torch.Tensor,
    ) -> torch.Tensor:
        if not _use_triton(pos, "density_scatter"):
            dmap = batched_density_scatter_reference(
                pos, N, hw, hh, bin_x_lo, bin_x_hi, bin_y_lo, bin_y_hi,
            )
            ctx.save_for_backward(pos, hw, hh, bin_x_lo, bin_x_hi,
                                  bin_y_lo, bin_y_hi)
            ctx.N = N
            ctx._triton_path = False
            return dmap

        gc = bin_x_lo.numel()
        gr = bin_y_lo.numel()
        bin_w = float(bin_x_lo[1] - bin_x_lo[0]) if gc > 1 else float(bin_x_hi[0] - bin_x_lo[0])
        bin_h = float(bin_y_lo[1] - bin_y_lo[0]) if gr > 1 else float(bin_y_hi[0] - bin_y_lo[0])
        px = pos[:, :N]
        py = pos[:, N:]
        dmap = _density_triton_forward(px, py, hw, hh, bin_w, bin_h, gr, gc)

        ctx.save_for_backward(px, py, hw, hh)
        ctx.bin_w = bin_w
        ctx.bin_h = bin_h
        ctx.gr = gr
        ctx.gc = gc
        ctx.N = N
        ctx._triton_path = True
        return dmap

    @staticmethod
    def backward(ctx, grad_dmap: torch.Tensor):                             
        if not ctx._triton_path:
            pos, hw, hh, bin_x_lo, bin_x_hi, bin_y_lo, bin_y_hi = ctx.saved_tensors
            with torch.enable_grad():
                pos_d = pos.detach().requires_grad_(True)
                dmap = batched_density_scatter_reference(
                    pos_d, ctx.N, hw, hh, bin_x_lo, bin_x_hi, bin_y_lo, bin_y_hi,
                )
                (grad_pos,) = torch.autograd.grad(dmap, pos_d, grad_outputs=grad_dmap)
            return (grad_pos, None, None, None, None, None, None, None)

        px, py, hw, hh = ctx.saved_tensors
        grad_px, grad_py = _density_triton_backward(
            px, py, hw, hh, ctx.bin_w, ctx.bin_h,
            grad_dmap, ctx.gr, ctx.gc,
        )
        grad_pos = torch.cat([grad_px, grad_py], dim=1)                     
        return (grad_pos, None, None, None, None, None, None, None)

def batched_density_scatter(
    pos: torch.Tensor,
    N: int,
    hw: torch.Tensor,
    hh: torch.Tensor,
    bin_x_lo: torch.Tensor,
    bin_x_hi: torch.Tensor,
    bin_y_lo: torch.Tensor,
    bin_y_hi: torch.Tensor,
) -> torch.Tensor:

    return _BatchedDensityScatter.apply(
        pos, N, hw, hh, bin_x_lo, bin_x_hi, bin_y_lo, bin_y_hi,
    )

@torch.no_grad()
def batched_route_demand_reference(
    pos: torch.Tensor,           
    N: int,
    pair_src: torch.Tensor,      
    pair_snk: torch.Tensor,      
    pair_src_off: torch.Tensor,  
    pair_snk_off: torch.Tensor,  
    pair_w: torch.Tensor,        
    port_xy: torch.Tensor,       
    gr: int,
    gc: int,
    bin_w: float,
    bin_h: float,
) -> Tuple[torch.Tensor, torch.Tensor]:

    B = pos.shape[0]
    device = pos.device
    if pair_src.numel() == 0:
        z = torch.zeros(B, gr, gc, device=device)
        return z, z.clone()

    px = pos[:, :N]
    py = pos[:, N:]
    macro_pos = torch.stack([px, py], dim=-1)                          
    port_B = port_xy.unsqueeze(0).expand(B, -1, -1)
    all_pos = torch.cat([macro_pos, port_B], dim=1)

    src_xy = all_pos[:, pair_src]
    snk_xy = all_pos[:, pair_snk]
    x_src = src_xy[..., 0] + pair_src_off[:, 0]
    y_src = src_xy[..., 1] + pair_src_off[:, 1]
    x_snk = snk_xy[..., 0] + pair_snk_off[:, 0]
    y_snk = snk_xy[..., 1] + pair_snk_off[:, 1]

    c_src = (x_src / bin_w).floor().long().clamp(0, gc - 1)
    r_src = (y_src / bin_h).floor().long().clamp(0, gr - 1)
    c_snk = (x_snk / bin_w).floor().long().clamp(0, gc - 1)
    r_snk = (y_snk / bin_h).floor().long().clamp(0, gr - 1)

    c_lo = torch.minimum(c_src, c_snk)
    c_hi = torch.maximum(c_src, c_snk)
    r_lo = torch.minimum(r_src, r_snk)
    r_hi = torch.maximum(r_src, r_snk)

    c_range = torch.arange(gc, device=device)
    r_range = torch.arange(gr, device=device)

    c_mask = ((c_range.view(1, 1, -1) >= c_lo.unsqueeze(-1)) &
              (c_range.view(1, 1, -1) <  c_hi.unsqueeze(-1))).to(pos.dtype)
    H_contrib = c_mask * pair_w.view(1, -1, 1)
    flat_idx_h = r_src.unsqueeze(-1) * gc + c_range.view(1, 1, -1)
    H_flat = torch.zeros(B, gr * gc, device=device, dtype=pos.dtype)
    H_flat.scatter_add_(1, flat_idx_h.reshape(B, -1), H_contrib.reshape(B, -1))

    r_mask = ((r_range.view(1, 1, -1) >= r_lo.unsqueeze(-1)) &
              (r_range.view(1, 1, -1) <  r_hi.unsqueeze(-1))).to(pos.dtype)
    V_contrib = r_mask * pair_w.view(1, -1, 1)
    flat_idx_v = r_range.view(1, 1, -1) * gc + c_snk.unsqueeze(-1)
    V_flat = torch.zeros(B, gr * gc, device=device, dtype=pos.dtype)
    V_flat.scatter_add_(1, flat_idx_v.reshape(B, -1), V_contrib.reshape(B, -1))

    return H_flat.view(B, gr, gc), V_flat.view(B, gr, gc)

if _HAS_TRITON:                                                            

    @triton.jit                                                            
    def _route_demand_forward_kernel(
        x_src_ptr,        
        y_src_ptr,        
        x_snk_ptr,        
        y_snk_ptr,        
        pair_w_ptr,       
        H_ptr,            
        V_ptr,            
        bin_w,
        bin_h,
        P,
        gr,
        gc,
    ):
        pair_id = tl.program_id(0)
        batch_id = tl.program_id(1)
        if pair_id >= P:
            return

        xs = tl.load(x_src_ptr + batch_id * P + pair_id)
        ys = tl.load(y_src_ptr + batch_id * P + pair_id)
        xt = tl.load(x_snk_ptr + batch_id * P + pair_id)
        yt = tl.load(y_snk_ptr + batch_id * P + pair_id)
        w  = tl.load(pair_w_ptr + pair_id)

        c_src = tl.maximum(tl.minimum((xs / bin_w).to(tl.int32), gc - 1), 0)
        r_src = tl.maximum(tl.minimum((ys / bin_h).to(tl.int32), gr - 1), 0)
        c_snk = tl.maximum(tl.minimum((xt / bin_w).to(tl.int32), gc - 1), 0)
        r_snk = tl.maximum(tl.minimum((yt / bin_h).to(tl.int32), gr - 1), 0)

        c_lo = tl.minimum(c_src, c_snk)
        c_hi = tl.maximum(c_src, c_snk)
        r_lo = tl.minimum(r_src, r_snk)
        r_hi = tl.maximum(r_src, r_snk)

        for c in range(c_lo, c_hi):
            tl.atomic_add(H_ptr + (batch_id * gr + r_src) * gc + c, w)

        for r in range(r_lo, r_hi):
            tl.atomic_add(V_ptr + (batch_id * gr + r) * gc + c_snk, w)

@torch.no_grad()
def batched_route_demand(
    pos: torch.Tensor,
    N: int,
    pair_src: torch.Tensor,
    pair_snk: torch.Tensor,
    pair_src_off: torch.Tensor,
    pair_snk_off: torch.Tensor,
    pair_w: torch.Tensor,
    port_xy: torch.Tensor,
    gr: int,
    gc: int,
    bin_w: float,
    bin_h: float,
) -> Tuple[torch.Tensor, torch.Tensor]:

    if not _use_triton(pos, "route_demand"):
        return batched_route_demand_reference(
            pos, N, pair_src, pair_snk, pair_src_off, pair_snk_off, pair_w,
            port_xy, gr, gc, bin_w, bin_h,
        )

    B = pos.shape[0]
    device = pos.device
    dtype = pos.dtype
    P = pair_src.shape[0]
    if P == 0:
        z = torch.zeros(B, gr, gc, device=device, dtype=dtype)
        return z, z.clone()

    px = pos[:, :N]
    py = pos[:, N:]
    macro_pos = torch.stack([px, py], dim=-1)                              
    port_B = port_xy.unsqueeze(0).expand(B, -1, -1)
    all_pos = torch.cat([macro_pos, port_B], dim=1)                        

    src_xy = all_pos[:, pair_src]                                          
    snk_xy = all_pos[:, pair_snk]
    x_src = (src_xy[..., 0] + pair_src_off[:, 0]).contiguous()             
    y_src = (src_xy[..., 1] + pair_src_off[:, 1]).contiguous()
    x_snk = (snk_xy[..., 0] + pair_snk_off[:, 0]).contiguous()
    y_snk = (snk_xy[..., 1] + pair_snk_off[:, 1]).contiguous()

    H = torch.zeros(B, gr, gc, device=device, dtype=dtype)
    V = torch.zeros(B, gr, gc, device=device, dtype=dtype)
    grid = (P, B)
    _route_demand_forward_kernel[grid](                                    
        x_src, y_src, x_snk, y_snk, pair_w.contiguous(),
        H, V, float(bin_w), float(bin_h),
        P, gr, gc,
    )
    return H, V

def _test_wa_wl_reference_self_consistent() -> None:

    torch.manual_seed(0)
    B, N, P, F = 2, 8, 16, 4
    num_nets = 5
    pos = torch.randn(B, 2 * N) * 10
    pin_mac = torch.randint(0, N, (P,))
    pin_net = torch.randint(0, num_nets, (P,))
    pin_offset = torch.randn(P, 2)
    fix_xy = torch.randn(F, 2) * 10
    fix_net = torch.randint(0, num_nets, (F,))
    nw = torch.ones(num_nets)
    gamma = torch.full((B,), 2.0)

    wl = batched_wa_wirelength_reference(
        pos, N, pin_mac, pin_net, pin_offset, fix_xy, fix_net,
        num_nets, nw, gamma,
    )
    assert wl.shape == (B,), f"wl shape {wl.shape} != ({B},)"
    assert torch.isfinite(wl).all(), "reference WL produced non-finite output"
    print(f"  [ok] WA-WL reference self-consistent  wl={wl.tolist()}")

def _test_wa_wl_grad_finite() -> None:

    torch.manual_seed(0)
    B, N, P, F = 2, 8, 16, 4
    num_nets = 5
    pos = (torch.randn(B, 2 * N) * 10).requires_grad_(True)
    pin_mac = torch.randint(0, N, (P,))
    pin_net = torch.randint(0, num_nets, (P,))
    pin_offset = torch.randn(P, 2)
    fix_xy = torch.randn(F, 2) * 10
    fix_net = torch.randint(0, num_nets, (F,))
    nw = torch.ones(num_nets)
    gamma = torch.full((B,), 2.0)

    wl = batched_wa_wirelength(
        pos, N, pin_mac, pin_net, pin_offset, fix_xy, fix_net,
        num_nets, nw, gamma,
    )
    wl.sum().backward()
    g = pos.grad
    assert g is not None and torch.isfinite(g).all(), "WA-WL grad non-finite"
    assert g.abs().sum() > 0, "WA-WL grad all zero — backward not flowing"
    print(f"  [ok] WA-WL autograd flows  ‖grad‖={g.norm().item():.2f}")

def _test_density_scatter_reference() -> None:

    torch.manual_seed(1)
    B, N = 2, 12
    gr, gc = 8, 8
    cw, ch = 10.0, 10.0
    bin_w, bin_h = cw / gc, ch / gr
    hw = torch.rand(N) * 0.3 + 0.2                
    hh = torch.rand(N) * 0.3 + 0.2

    px = (torch.rand(B, N) * (cw - 2 * hw) + hw)
    py = (torch.rand(B, N) * (ch - 2 * hh) + hh)
    pos = torch.cat([px, py], dim=1)
    bin_x_lo = torch.linspace(0, cw - bin_w, gc)
    bin_x_hi = bin_x_lo + bin_w
    bin_y_lo = torch.linspace(0, ch - bin_h, gr)
    bin_y_hi = bin_y_lo + bin_h

    dmap = batched_density_scatter(pos, N, hw, hh, bin_x_lo, bin_x_hi,
                                    bin_y_lo, bin_y_hi)
    total = dmap.sum(dim=(1, 2))                  
    expect = (4.0 * hw * hh).sum().expand(B)
    assert torch.allclose(total, expect, rtol=1e-4), (
        f"area mismatch: got {total.tolist()}  expected {expect.tolist()}"
    )
    print(f"  [ok] density-scatter conserves area  total={total.tolist()}")

def _test_density_scatter_grad_finite() -> None:

    torch.manual_seed(2)
    B, N = 2, 8
    gr, gc = 6, 6
    cw, ch = 8.0, 8.0
    bin_w, bin_h = cw / gc, ch / gr
    hw = torch.full((N,), 0.4)
    hh = torch.full((N,), 0.4)
    pos = (torch.rand(B, 2 * N) * (cw - 1.0) + 0.5).requires_grad_(True)
    bin_x_lo = torch.linspace(0, cw - bin_w, gc)
    bin_x_hi = bin_x_lo + bin_w
    bin_y_lo = torch.linspace(0, ch - bin_h, gr)
    bin_y_hi = bin_y_lo + bin_h
    dmap = batched_density_scatter(pos, N, hw, hh, bin_x_lo, bin_x_hi,
                                    bin_y_lo, bin_y_hi)
    (dmap * dmap).sum().backward()
    g = pos.grad
    assert g is not None and torch.isfinite(g).all()
    print(f"  [ok] density-scatter autograd flows  ‖grad‖={g.norm().item():.2f}")

def _test_route_demand_reference() -> None:

    torch.manual_seed(3)
    B, N, P = 2, 6, 20
    gr, gc = 8, 8
    cw, ch = 10.0, 10.0
    bin_w, bin_h = cw / gc, ch / gr
    pos = torch.rand(B, 2 * N) * cw
    pair_src = torch.randint(0, N, (P,))
    pair_snk = torch.randint(0, N, (P,))
    pair_src_off = torch.zeros(P, 2)
    pair_snk_off = torch.zeros(P, 2)
    pair_w = torch.ones(P)
    port_xy = torch.zeros(0, 2)
    H, V = batched_route_demand(pos, N, pair_src, pair_snk,
                                pair_src_off, pair_snk_off, pair_w,
                                port_xy, gr, gc, bin_w, bin_h)
    assert H.shape == (B, gr, gc), f"H shape {H.shape}"
    assert V.shape == (B, gr, gc), f"V shape {V.shape}"
    assert (H + V).sum() > 0, "route demand all zero — pairs not contributing"
    print(f"  [ok] route-demand ref  H_sum={H.sum().item():.0f}  V_sum={V.sum().item():.0f}")

def _test_triton_paths_skipped_off_cuda() -> None:

    if torch.cuda.is_available():
        print("  [skip] off-CUDA fallback (CUDA present)")
        return
    for kernel in _TRITON_KERNELS_READY:

        _TRITON_KERNELS_READY[kernel] = True
    fake_t = torch.zeros(1)
    assert not _use_triton(fake_t, "wa_wirelength"), "Triton dispatched off-CUDA"
    for kernel in _TRITON_KERNELS_READY:
        _TRITON_KERNELS_READY[kernel] = False
    print("  [ok] off-CUDA Triton dispatch correctly skipped")

def _cuda_skip(label: str) -> bool:
    if not (_HAS_TRITON and torch.cuda.is_available()):
        print(f"  [skip] {label} (no CUDA + triton)")
        return True
    return False

def _make_synthetic_wl_inputs(device: torch.device, seed: int = 0):

    torch.manual_seed(seed)
    B, N, P, F = 4, 32, 64, 8
    num_nets = 16
    pos = (torch.randn(B, 2 * N, device=device) * 10).requires_grad_(True)
    pin_mac    = torch.randint(0, N, (P,), device=device)
    pin_net    = torch.randint(0, num_nets, (P,), device=device)
    pin_offset = torch.randn(P, 2, device=device)
    fix_xy     = (torch.randn(F, 2, device=device) * 10) if F else torch.zeros(0, 2, device=device)
    fix_net    = torch.randint(0, num_nets, (F,), device=device)
    nw         = torch.ones(num_nets, device=device)
    gamma      = torch.full((B,), 2.0, device=device)
    return pos, N, pin_mac, pin_net, pin_offset, fix_xy, fix_net, num_nets, nw, gamma

def _test_wa_wl_triton_matches_reference() -> None:

    if _cuda_skip("WA-WL Triton↔ref"):
        return
    dev = torch.device("cuda")
    args = _make_synthetic_wl_inputs(dev)
    pos, N, pin_mac, pin_net, pin_offset, fix_xy, fix_net, num_nets, nw, gamma = args

    _TRITON_KERNELS_READY["wa_wirelength"] = False
    pos_ref = pos.detach().clone().requires_grad_(True)
    wl_ref = batched_wa_wirelength(
        pos_ref, N, pin_mac, pin_net, pin_offset, fix_xy, fix_net,
        num_nets, nw, gamma,
    )
    wl_ref.sum().backward()
    grad_ref = pos_ref.grad.detach().clone()

    _TRITON_KERNELS_READY["wa_wirelength"] = True
    pos_tri = pos.detach().clone().requires_grad_(True)
    wl_tri = batched_wa_wirelength(
        pos_tri, N, pin_mac, pin_net, pin_offset, fix_xy, fix_net,
        num_nets, nw, gamma,
    )
    wl_tri.sum().backward()
    grad_tri = pos_tri.grad.detach().clone()

    assert torch.allclose(wl_ref, wl_tri, rtol=1e-3, atol=1e-3), \
        f"WA-WL forward mismatch  ref={wl_ref.tolist()}  triton={wl_tri.tolist()}"
    assert torch.allclose(grad_ref, grad_tri, rtol=1e-2, atol=1e-2), \
        f"WA-WL grad mismatch  max abs err={(grad_ref-grad_tri).abs().max().item():.4g}"
    print(f"  [ok] WA-WL Triton matches ref  wl_max_err="
          f"{(wl_ref-wl_tri).abs().max().item():.4g}  "
          f"grad_max_err={(grad_ref-grad_tri).abs().max().item():.4g}")

def _test_density_scatter_triton_matches_reference() -> None:
    if _cuda_skip("density-scatter Triton↔ref"):
        return
    dev = torch.device("cuda")
    torch.manual_seed(0)
    B, N = 4, 32
    gr, gc = 8, 8
    cw, ch = 16.0, 16.0
    bin_w, bin_h = cw / gc, ch / gr
    hw = (torch.rand(N, device=dev) * 0.5 + 0.5)
    hh = (torch.rand(N, device=dev) * 0.5 + 0.5)
    pos = (torch.rand(B, 2 * N, device=dev) * (cw - 2.0) + 1.0).requires_grad_(True)
    bin_x_lo = torch.linspace(0, cw - bin_w, gc, device=dev)
    bin_x_hi = bin_x_lo + bin_w
    bin_y_lo = torch.linspace(0, ch - bin_h, gr, device=dev)
    bin_y_hi = bin_y_lo + bin_h

    _TRITON_KERNELS_READY["density_scatter"] = False
    pos_ref = pos.detach().clone().requires_grad_(True)
    dmap_ref = batched_density_scatter(pos_ref, N, hw, hh,
                                        bin_x_lo, bin_x_hi, bin_y_lo, bin_y_hi)
    (dmap_ref * dmap_ref).sum().backward()
    grad_ref = pos_ref.grad.detach().clone()

    _TRITON_KERNELS_READY["density_scatter"] = True
    pos_tri = pos.detach().clone().requires_grad_(True)
    dmap_tri = batched_density_scatter(pos_tri, N, hw, hh,
                                        bin_x_lo, bin_x_hi, bin_y_lo, bin_y_hi)
    (dmap_tri * dmap_tri).sum().backward()
    grad_tri = pos_tri.grad.detach().clone()

    assert torch.allclose(dmap_ref, dmap_tri, rtol=1e-3, atol=1e-4), \
        f"density forward mismatch  max abs err={(dmap_ref-dmap_tri).abs().max().item():.4g}"
    assert torch.allclose(grad_ref, grad_tri, rtol=1e-2, atol=1e-2), \
        f"density grad mismatch  max abs err={(grad_ref-grad_tri).abs().max().item():.4g}"
    print(f"  [ok] density Triton matches ref  fwd_max_err="
          f"{(dmap_ref-dmap_tri).abs().max().item():.4g}  "
          f"grad_max_err={(grad_ref-grad_tri).abs().max().item():.4g}")

def _test_route_demand_triton_matches_reference() -> None:
    if _cuda_skip("route-demand Triton↔ref"):
        return
    dev = torch.device("cuda")
    torch.manual_seed(0)
    B, N, P = 4, 16, 40
    gr, gc = 8, 8
    cw, ch = 16.0, 16.0
    bin_w, bin_h = cw / gc, ch / gr
    pos = torch.rand(B, 2 * N, device=dev) * cw
    pair_src = torch.randint(0, N, (P,), device=dev)
    pair_snk = torch.randint(0, N, (P,), device=dev)
    pair_src_off = torch.zeros(P, 2, device=dev)
    pair_snk_off = torch.zeros(P, 2, device=dev)
    pair_w = torch.ones(P, device=dev)
    port_xy = torch.zeros(0, 2, device=dev)

    _TRITON_KERNELS_READY["route_demand"] = False
    H_ref, V_ref = batched_route_demand(pos, N, pair_src, pair_snk,
                                         pair_src_off, pair_snk_off, pair_w,
                                         port_xy, gr, gc, bin_w, bin_h)

    _TRITON_KERNELS_READY["route_demand"] = True
    H_tri, V_tri = batched_route_demand(pos, N, pair_src, pair_snk,
                                         pair_src_off, pair_snk_off, pair_w,
                                         port_xy, gr, gc, bin_w, bin_h)

    assert torch.allclose(H_ref, H_tri, rtol=1e-4, atol=1e-4), \
        f"route H mismatch  max abs err={(H_ref-H_tri).abs().max().item():.4g}"
    assert torch.allclose(V_ref, V_tri, rtol=1e-4, atol=1e-4), \
        f"route V mismatch  max abs err={(V_ref-V_tri).abs().max().item():.4g}"
    print(f"  [ok] route-demand Triton matches ref  H_err="
          f"{(H_ref-H_tri).abs().max().item():.4g}  "
          f"V_err={(V_ref-V_tri).abs().max().item():.4g}")

def _main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="Run kernel self-tests")
    ap.add_argument("--enable-triton", action="store_true",
                    help="Flip every _TRITON_KERNELS_READY flag to True before "
                         "testing. Use this once the Triton paths are wired and "
                         "you want to exercise them against the reference on CUDA.")
    args = ap.parse_args()
    if not args.test:
        ap.print_help()
        return
    if args.enable_triton:
        for k in _TRITON_KERNELS_READY:
            _TRITON_KERNELS_READY[k] = True
        print(f"Triton paths enabled for: {sorted(_TRITON_KERNELS_READY)}")
    print("Running triton_kernels self-tests...")
    _test_wa_wl_reference_self_consistent()
    _test_wa_wl_grad_finite()
    _test_density_scatter_reference()
    _test_density_scatter_grad_finite()
    _test_route_demand_reference()
    _test_triton_paths_skipped_off_cuda()

    _test_wa_wl_triton_matches_reference()
    _test_density_scatter_triton_matches_reference()
    _test_route_demand_triton_matches_reference()
    print("All self-tests passed.")

if __name__ == "__main__":
    _main()
