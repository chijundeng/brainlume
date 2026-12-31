"""Colour maps: encelux's own, seaborn's, and the grouped menu used by the HTML viewer."""
import base64

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

MAPS = {
    'lux_div': ['#16325C', '#2F6694', '#6FA3C4', '#BCD5E2', '#F4F1EC', '#F3C9B1', '#E08D6D', '#B8443F', '#6E1423'],
    'lux_seq': ['#F6EFE6', '#F3D2A8', '#EBA57B', '#D9705F', '#B0415E', '#772A5F', '#3B1A4A'],
    'lux_ice': ['#0B1B33', '#123F6B', '#1C74A6', '#3FAFC9', '#98DCD9', '#F1FBF4'],
    'lux_teal': ['#F3F7F3', '#C6E3D8', '#8ACABD', '#4AA6A3', '#247C85', '#165264', '#0D2C40'],
    'lux_neon': ['#1B2CC1', '#3E7BFA', '#38D6E8', '#E9FBFF', '#FFB86B', '#FF5C7A', '#C4167F'],
}
for _n, _c in MAPS.items():
    _m = LinearSegmentedColormap.from_list(_n, _c, 512)
    for _q in (_m, _m.reversed()):
        if _q.name not in colormaps: colormaps.register(_q)

# seaborn's six colour maps (BSD-3-Clause, (c) Michael Waskom), 8-bit tables, so they work without seaborn installed.
# If seaborn has been imported first, its own registration is kept.
SEABORN = {
    'rocket': '0|goc1sVkg8wLj)2L~Mp2p$Rv9}5W}4GJL+3nCB;BM}TF6AdL44ki{3Cl?PW7!N5L5GorHD;*Im9uh4e5-uSVFd`E%Bos0w6f-9kG$<7{Di$^?7B?*yI4&1CFc&&87&|i<JTw_SH5ooP89z80Ksp*hJQ_kh8bUuCLqHouLK{Ux97aVPM@Ae-NE}E>9Z5?aN=zL~P8~~79ZXRkO;a9CR31)N9#2>vPgx#NTOLtd9#LK&QeYoaVINatA5&x>RAwJkXdhK+A607~R&5_vZXZ{0A6Ic7S92d&bst!EA6R%FS$ZE?dmmYSA6kDNT7e!~f*x9g9$JPTTZbN7i5^>v9b1eYTaF!DkR4l+99xqdTa_GJmmFJ|8(W$iTbvtPo*G-98e5?nTca6Uq#0YL8Cs|qTB;aYs~B3X7g?_tS+EybvKLsi7Fe|wSGN{dxfWNt7FN6#R=pNgzZO)%7gWL*Q^Xfj#TZh@8Bxd?QOX)n%NtM498S(1PR|}q(H~6GAWYLCOVuJu)+9;SB}v#PNZBYy+bKreD@NTcMcyt%-!DYqF+<@qLgF++<2FI$I6>t(K;}C@=RH5@KR@U|KIuX}>O?;4Mn3CEKI}?9>`XrGPCo5WKJHRK?o>bTRzUAqK<`>X@LWRhUPAC-L-Arn@nl8uW=8U7NAhV%@@q-*ZA<cRO!IL~^K(w~bWrnlQS*3G^m<hEd{y*)SM+~a^nqIRgIn~3UG#=t^@w2giedGOWA%+>^^a!tkZ1LhY4wzA^_Fb)mu~f$aQ2&V_MCI}o^|%1clM!p_M>|Cq<r?Ke)gz<_NjsPtAqBfh4!w8_OOZev5WSzjrO#U_O_AsxRds|mG--r_Pm+)zMJ;Ho%X?>_rjw0#H9DeruWCF_sOdF%B=UyulLQd_s_HU(6#u{xcJk$_|&}k*1q`H!1&q2_}azz+{gLd$@$;Q`QXj@;?Viy()s1o`sUX9=-B${+WPC=',
    'mako': '3j_rX1O^TT2oDAc5C#en2MiJj4HF3u6bTR&3KA9z6Bi5>7!4K~4j38^85<8891t8G5gi^8A0HARAQK`X6eA)OB_kCkBo-(o7bzweD<>E&C>bs(889gtF)AA~D;zZ}95yW-I4&MJE*?8CA3ZQ2J~1IcF(E=SB11DHMKmNwG$lwiB}z3WOg1M?Hz-dxC{Z{mQ#dMAIV)B=ELb`$SvxITJ1$*2FJC+`U_3EmJuzfGGG;zAXFfD(J~eAUHf=vPZ$CG1Ksa(hIdniec0fCLKs<RtJ$peueL+5dK|g>&K!QO*gh4`uK|_Z@M2J8}ia<w;KuC>1Nsd2Ck3UP0KTMK7O_M%Pls-_EJyDfCQkFbZmpoONJ64!GSD8ClnmSpUI$N7MT$?#voH<^cIA5GNVVyW)oj7BiH)NhSWu7-?o;PTpHff(WYM(Z1pEhiuHf^9bZ=g1Cpf+)!HFBXfbD=eKp*3}(HFlykc%n6VqBVM=HG88qe4{meqcwh{G=HQtfTT2nq%?!2G=!xzg{3rxr8I}8G>E1&iKaA*rZkMFG>xY;j;Az_r!<hLG?Az@lBhJ3s5F(SG?u9}m#H+EsWh3YG@7b4o2oUOsx_XfHJ__BpsO{Zt2UymHlwRHq^mcjtT(2tH>j*QsjN7vtU0T!IjpQYt*kn(tvj!+Jh81jvaLO{tv<A^Keeqtwyi+7twFf0Lb<I&x~)XKtwp`9M!u~_zpY5Xtx3VHOTw*8!>vuktxv_RP{yrN$E{PztyRjcSIezg%&l9^tzONoV9u;!&#Yz8t!UA$YSOK3)2(pSt#j0^cGa$V)~<ZkuYcFCg4nQy*|CV(v5VTWj@z@5+q9J2wU*trnccRW-nX9LxS`*<q~N=z;k>Egy{qEBuH(S4<iWD!!nNhZx8}vU=Eu9|$iC>x!0F7w>CMFI&&KP~$n4U}?bOWe*3RzN(C^vO@Y~e!+}82l*z(}o^Wog|<KFe<',
    'flare': '?XZFEuYm2Yf9<V*?W}(7tA6aNee9`x?5KR~r+e(Cd+eop?4)_@qj~J2c<iBg?4Wn-pLXk>cI%yW>zsA#n{?}%bL*LN>zQ)vm~!ivaq5<F>XmTnlyB;jZ|ah6>XB~hkZtOZZ0e3|>5XgYjBDwOYUzq<>4|CSh-m4DXz7M$=!IwKgl6c2X6S-t=z(SEfMn=@WaoZk=Y3=6d}HT(V&{5d=6PY}cwy#uVCHsU=5=7@bYJCjU*&RN<#Ar+a9-qZUgU0G<ZWH#Y+d7PUE^w9<7r*vXk6lFT;gV2;$>XnWL)86T;XC|;9*?gU|ir|T;E?@-(FnaU0mK=T;5w;-CA7TSzO#$T-;Y&+g4rMR$bavUD{M#*;8HFQeN0nUe{4x*HB*8PhZwgU)4@u)J<U2OkmSYVA4xq(n?{`N@37RV$exq&q!j<M`O)LW6VZl%tmC(MP$lFWXVKj$V6qxLuJQ9X2wHi#X@GpLTAH4XTm{e!9i%jKxn`~Xum*dzCUTbKWV%_X}dpax;|>TK5Do=YqvdXwmoaLJ!`Z*YqLCTvOH|DJZ!N%Y_L0RuRCq7J8i8yZLB(Nt2%9}I&P^tZm2nKr#Wt>Ic}vnZlpMGqd0G(IB%giZ=pADpf_)yH*cOdaGf@AoHlTqHgK9YaG5o5m^E;hHE@<SaFsN0lr(UZG;xzOagsA}ku!0SGjWeIagH)^jWThJGI5JCaf&f<i7|1AF>!}6afdN+hA?r3FmZ%1af2{$f-i7^FK~b_aDOjwelKu+E^vG<aC<IrdM<EzE^l})Z+9(kb}espEpK%#Z*(ngb1ZIhEN*cuZg4DaZ!B$YENyKoZEP!TYb$JOD{N^iY-lQMXDVxEDr;pbYh)^FWGZT7DQaRVYGEm9U@2)|DQR9PXk931TqtN;C}&zHXIUp_SSMy!CuUbCW>zL<RVHOrCS_A5Wl|+%Q6*$hC1g(|V^1VwP9$SZBx6h?VoM`p',
    'crest': 'rOl9}%#fqZk)q3ypv#e;%8{PRk)6qroXC-z$dQ`Ik(tMln8uNo#*vl9k(9-elf;pd#F3H1k&wfYkHV3T!jX-^k&D5RiolVHzmbT)k%zvKhQ5)7y^(~yk%GLDfxMA`yODppk$$?7eY%l+xsiLhk$Je0c({>ww~=<Yk#)9^bheOlwUBbOka4t-aI=tavyg7GkZrP%Y_X7Qv5;!8kZG`xXs?iGu8?M~kY%lqWUY{6tdL@?kYcNlVXBZ|s*qo)kY1^fU8s;;sE}KykXxpZTBeX$rI1*qkXNLTSEP_uqmWgikW`|OQ=yPkp^#FbkWrtIP@j-co{&$TkWQVDPMwfVoRCbLkV~78OPY^LnvY4Dk4c!1NSKdDmybu6k4Bb{MU{_5m5)S}k3*D?Lz9m}l8-@>k3o@-K#`9?kd8l(jy{i$K8}t(j*dKyjy#NxJB*Gxi;g;rjyZ~sIEs!qiH<jjjyH&nHiwNhhmAFcjWmUgGlh*agpD$UjWL6bF@lXSf{ibMjW2<XE`W_KfQ&7Fj4XbPEPjkDeT*u7j4FJLDSM14dyFW0j3;`GCwYt}c#I`@j3sxBBzKD>c8eo*iz9W5B6N!)bc-Q#iy?B0AaaW!af={viyv@{A8(2tZ;BpniXLr>9&L&pY>FLhiXCf;9cqdlYKk0bi5zH&9B7FgXNeqUi5zB$9A$|dWQZJOh#X^x9b<?cVu&4Kh#g^v9bktYUxyuEhaO&s9$khWU4|Z9h8|mnA6teWT7@53g&$dkAXtSUSA-x}gdkRgAytGSRf8c^gCbLdB2t4QQi38;f+J9ZBT#`OPk|&(fh10VBu#)NOn@a!e<e$QB}#uLNq#0tekMqMCr5oJM|~$od?!VGC`EiIM0+ShdniJBDMETFL3$}bc_~17DnEECK6olUcq%=2Dm-^8J9aBOb}Kq|D>-#5ICU#Hbt^Y?D>ig2HFPXBb1XD-EHiT~GIA_2ax5`&',
    'icefire': 'z31Dy<=VI7*|g!=vftRR-Pf$!*Qwdor`Oe_)zzWX)Sl7Po6pmj&C-?2(v!;3kjT-E#?Xqy(1*g$gu%~&zt4WX&U?Ggc)8AXxXyC6&Th2LYqHH~u+3$!&10?2V5`ktsm)ra%~++)Rin*QqRmjC%}$=pOq|V0n$Aa<&PA5aLzK=zlFmPn&OVOMJdDpeiO)HQ&p3t9H-peOfzUU9&^LV0H+s-Gc+WX?&pLC?J8{iDZp=Px%Rgz!L1)K8WyM2d!$n}hMqa*0T)anGxky;HNmjE-RIo`>tx8a-N>8OpO`%Clo=HlYNJ*AQN0LWIjz&d_MMH)}LV`m<e?mZeK|XgsJ#;=ia6LP1JUVGRIA%FFV>mWnH#J-~G+8t=Rx>eEGB8jvFHJBmN-ix(Ei6SWD?%$OKq@IcDJVNACpjl3HYO!BB_%Q>Brqf+E+Zl>A|fjyAt@msC?OywARr|mA0!_iBOf0jA08ne9v~kcA0HkbA08ec9v&ec9wHtdBOV?l9v>ziA159kDIOpy9w00pAuS&vFCQW?A0sm$BQ+o-Hy|ZBAtpN^Cp{u4KO!hWBPl~8Dn=wLNF*#uB`!@RFHa^gQYSG~Co)$kGg>G#Tq!kQDK=s$H)JX}XDT^rD>`i}J8&yJax6V{EIxQFKYJ}eel0+OEkT4WLWeCviY`NqE<=zmM3XK=mM%n@E<~I!MV~K3qAx_HFGQ#?M5{1Et}#QgGD5R6LAEqOxivt$Hb1^MKEOFW!#X_0JUqueJIOyf%t1NMLpabyH_}Hp(@8efOEuR{HQ7)!+EX;#RW#mLGv8V>;aoG~Uo+!kGv#D6=4UkLYBcC=HR*3Q>T)>ibvo>LJMDWu?S4S+fkN+uMem15@QF+Dj85^7QSy>i@|9Tgm|OFjU-X@0^`K_;qiXi0ZT6^f_p5dHu6g*deE73~`L=}mxQF_?i~GKh`@xd@!<PKUn*GV1{mh~M&ZYj*ssGfh',
    'vlag': 'BWb-RYP~6Jyew_JFK)asZ@e^cyf$&XIdZ%^bG$utygzlkLUz1Fcf3Y;yhwSxN_)Iae7sJ5yik6;QGdKsfV@?KyjOy}S%bY>guPsay<UdBV28b8h`nTqzGaHOXN$gRjJ|4(zif`bZjirkk-u@0z;lzpb(Fw%mBDzH!FiX#dziv~nZkaW!hoB@f}F#Hoy3Kn#D}27h@r)bqQ#4&#*L)LkEO?urpJ<}$djnZm8r;=tI3$G$(pUoo36{9ugjmX%%HK%qO#4Sw9Tcp&ZoA{sJG9mxX`P)(5<`Cue{N)z0$J2)3d+RwZPQ3!qvFL)w;yiyT#YN#@D~d*ucrz!phpi%i6`w+sDq_$j{x%(A~??-p$kB&(z@1)!@?C;ndjT)!F0M+T_{X<=Wll+}`Hh;OF1r=;7k&;^XS%<?H6=?C0m~>FMq3>hA38@9ypJ@9y#O@AC5S^7HZY_44%g^Yr)h^!W7k`Stbr_4WGo_4@Vo`t|hs_4NAm^ZN7i`t$Po^6~oc@A>cU`R?ub?d$jJ>i6pC_UPyJ=jHX~<n-g>^Wxz0;NSA!-SOSq@Y~w&+Su>d*6!EU?bXxl)6(qH(Cg67>d(#U&CBV_$>_?+=g7wA$HnHw!{x)l<-)+^z`o<Zz2m*R;=H-xy13!Fw&1t5-?g*fw6fl^u->t*-LI|OuB+Uvs@tom+Nr17sHNGaq}ipS*rTA=qMz5Goz|b6)t#EvoSD>`m(-Y+)0dRem6Otxk<pTn(UFeOkB!fci_eUT&Wni6iHFUIh0KS9%!Pu>gn`O}f69S=$$x#wetXD#ddGWs$9Z?gcy+~gbj5XY#B*`Oa&N<MZo+SE!EI~7Y-+%2XuxS_zh`B>W@Nr(W4&WxykTIxU|zdkUAkRdxm#MfT3NVQSGQMIw^dcPR8zH5QngW0v`<g7O-`~*OtMN#u}Mm>M@X+mN3TRiu0lkuK|`!RLaaVOt2{rdIzFj6JgGN3',
}
for _n, _t in SEABORN.items():
    _m = ListedColormap(np.frombuffer(base64.b85decode(_t), np.uint8).reshape(-1, 3) / 255, _n)
    for _q in (_m, _m.reversed()):
        if _q.name not in colormaps: colormaps.register(_q)

GROUPS = {
    'encelux': list(MAPS),
    'Diverging': ['RdBu', 'RdYlBu', 'RdYlGn', 'Spectral', 'coolwarm', 'bwr', 'seismic', 'PiYG', 'PRGn', 'BrBG', 'PuOr', 'RdGy', 'berlin', 'managua', 'vanimo'],
    'Perceptually uniform': ['viridis', 'plasma', 'inferno', 'magma', 'cividis'],
    'Seaborn': list(SEABORN),
    'Sequential': ['Blues', 'Greens', 'Greys', 'Oranges', 'Purples', 'Reds', 'BuGn', 'BuPu', 'GnBu', 'OrRd', 'PuBu', 'PuBuGn', 'PuRd', 'RdPu', 'YlGn', 'YlGnBu', 'YlOrBr', 'YlOrRd',
                   'hot', 'afmhot', 'gist_heat', 'copper', 'bone', 'pink', 'gray', 'cool', 'Wistia', 'spring', 'summer', 'autumn', 'winter'],
    'Cyclic': ['twilight', 'twilight_shifted', 'hsv'],
    'Qualitative': ['tab10', 'tab20', 'tab20b', 'tab20c', 'Set1', 'Set2', 'Set3', 'Pastel1', 'Pastel2', 'Paired', 'Accent', 'Dark2'],
}


def table(cm):
    """The colour map's own entries, (N, 3) uint8."""
    return np.rint(cm(np.arange(cm.N))[:, :3] * 255).astype(np.uint8)


def viewer_maps():
    """{group: {name: base64 table}} for every matplotlib, seaborn and encelux colour map (reversed ones are a switch)."""
    enc = lambda n: base64.b64encode(table(colormaps[n]).tobytes()).decode()
    out = {g: {n: enc(n) for n in v if n in colormaps} for g, v in GROUPS.items()}; have = {n for v in out.values() for n in v} | {'grey', 'gist_grey', 'gist_yerg', 'Grays'}
    out['Other'] = {n: enc(n) for n in sorted(colormaps, key=str.lower) if not n.endswith('_r') and n not in have}
    return out


def get_cmap(name):
    """Any matplotlib or seaborn name, and seaborn palette codes such as 'light:#5A9', 'ch:s=.25,rot=-.25' or 'blend:#7AB,#EDA'."""
    if name in colormaps: return colormaps[name]
    try:
        import seaborn as sns
    except ImportError:
        if ':' in str(name): raise ValueError(f'the palette code {name!r} needs seaborn: pip install seaborn') from None
    else:
        try: return sns.color_palette(name, as_cmap=True)
        except ValueError: pass
    import difflib
    raise ValueError(f'unknown colour map {name!r}' + (f'; did you mean {", ".join(m)}?' if (m := difflib.get_close_matches(str(name), list(colormaps), 3)) else ''))
