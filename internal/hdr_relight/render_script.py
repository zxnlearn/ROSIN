import os
import time
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.autograd import Variable
from torch.utils.data import DataLoader, Dataset



class ANDataset(Dataset):
    def __init__(self, idx,path, transforms_=None,partMask=0):
        self.transform = transforms.Compose(transforms_)

        self.albedo_files =[]
        self.normal_files =[]
        self.mask_files = []
        self.partmask_files = []
        self.albedo_files.append(os.path.join(path, f'hdr_relight_reflectance_{idx}.png'))
        self.normal_files.append(os.path.join(path, f'hdr_relight_normals_{idx}.png'))
        self.mask_files.append(os.path.join(path, f'hdr_relight_mask_{idx}.png'))
        for maskid in range(partMask):
            self.partmask_files.append(os.path.join(path, f'hdr_relight_partmask_{maskid}_{idx}.png'))
        # self.albedo_list.append(abledo)
        # self.normal_list = []
        # self.normal_list.append(normal)
        # self.mask_list = []
        # self.mask_list.append(mask)
    def __getitem__(self, index):

        albedo = Image.open(self.albedo_files[index])
        albedo = albedo.convert("RGB")
        normal = Image.open(self.normal_files[index])
        normal = normal.convert("RGB")
        mask = Image.open(self.mask_files[index])
        mask = mask.convert("L")
        pm_item=[]
        for id in range(len(self.partmask_files)):
            partmask = Image.open(self.partmask_files[id])
            partmask = partmask.convert("L")
            pm_item.append(self.transform(partmask))


        # albedo = Image.fromarray(np.uint8(device_get(self.albedo_list[index]))*255)
        # mask = Image.fromarray(np.uint8(device_get(self.mask_list[index]))*255)
        # normal = Image.fromarray(np.uint8(device_get(self.normal_list[index])))


        a_item = self.transform(albedo)
        n_item = self.transform(normal)
        m_item = self.transform(mask)


        return {"albedo": a_item, "normal": n_item, "mask": m_item, "partmask": pm_item}

    def __len__(self):
        return max(len(self.albedo_files), len(self.normal_files), len(self.mask_files))





def prepare_sh(data):
    data = data.permute(0, 2, 3, 1)
    return data

def prepare_sp(data):
    data[:,0,:,:] = -2*data[:,0,:,:]*data[:,2,:,:]
    data[:,1,:,:] = -2*data[:,1,:,:]*data[:,2,:,:]
    data[:,2,:,:] = -2*data[:,2,:,:]*data[:,2,:,:] + 1
    data = data.permute(0, 2, 3, 1)
    return data
def sp_layer(nm, L_SHcoeffs, gamma):
    img = torch.zeros(1,3,1024,1024)
    c1 = torch.tensor(0.429043)
    c2 = torch.tensor(0.511664)
    c3 = torch.tensor(0.743125)
    c4 = torch.tensor(0.886227)
    c5 = torch.tensor(0.247708)
    L_SHcoeffs0 = L_SHcoeffs
    for i in range(0,9):
        L_SHcoeffs[:]=0
        L_SHcoeffs[:,i,:]=1

    
        M_row1 = torch.stack(
            [
                c1 * L_SHcoeffs[:, 8, :],
                c1 * L_SHcoeffs[:, 4, :],
                c1 * L_SHcoeffs[:, 7, :],
                c2 * L_SHcoeffs[:, 3, :],
            ],
            dim=1,
        )
        M_row2 = torch.stack(
            [
                c1 * L_SHcoeffs[:, 4, :],
                -c1 * L_SHcoeffs[:, 8, :],
                c1 * L_SHcoeffs[:, 5, :],
                c2 * L_SHcoeffs[:, 1, :],
            ],
            dim=1,
        )
        M_row3 = torch.stack(
            [
                c1 * L_SHcoeffs[:, 7, :],
                c1 * L_SHcoeffs[:, 5, :],
                c3 * L_SHcoeffs[:, 6, :],
                c2 * L_SHcoeffs[:, 2, :],
            ],
            dim=1,
        )
        M_row4 = torch.stack(
            [
                c2 * L_SHcoeffs[:, 3, :],
                c2 * L_SHcoeffs[:, 1, :],
                c2 * L_SHcoeffs[:, 2, :],
                c4 * L_SHcoeffs[:, 0, :] - c5 * L_SHcoeffs[:, 6, :],
            ],
            dim=1,
        )

        M = torch.stack([M_row1, M_row2, M_row3, M_row4], dim=1)
        total_npix = nm.size()[:3]
        ones = torch.ones(total_npix)
        nm_homo = torch.cat([nm, torch.unsqueeze(ones, dim=-1)], dim=-1)

        M = torch.unsqueeze(torch.unsqueeze(M, dim=1), dim=1)

        nm_homo = torch.unsqueeze(torch.unsqueeze(nm_homo, dim=-1), dim=-1)
        tmp = torch.sum(nm_homo * M, dim=-3)
        E = torch.sum(tmp * nm_homo[:, :, :, :, 0, :], dim=-2)

        imgnew = E.pow(gamma)
        imgnew2 = imgnew[:,:,:,0]*L_SHcoeffs0[0,i,0]+imgnew[:,:,:,1]*L_SHcoeffs0[0,i,1]+imgnew[:,:,:,2]*L_SHcoeffs0[0,i,2]
        imgnew2 = E*torch.unsqueeze(imgnew2, dim=3)
        img = imgnew2.permute(0, 3, 1, 2)+img

    return img


def sh_layer(am, nm, L_SHcoeffs):

    c1 = torch.tensor(0.429043)
    c2 = torch.tensor(0.511664)
    c3 = torch.tensor(0.743125)
    c4 = torch.tensor(0.886227)
    c5 = torch.tensor(0.247708)

    
    M_row1 = torch.stack(
        [
            c1 * L_SHcoeffs[:, 8, :],
            c1 * L_SHcoeffs[:, 4, :],
            c1 * L_SHcoeffs[:, 7, :],
            c2 * L_SHcoeffs[:, 3, :],
        ],
        dim=1,
    )
    M_row2 = torch.stack(
        [
            c1 * L_SHcoeffs[:, 4, :],
            -c1 * L_SHcoeffs[:, 8, :],
            c1 * L_SHcoeffs[:, 5, :],
            c2 * L_SHcoeffs[:, 1, :],
        ],
        dim=1,
    )
    M_row3 = torch.stack(
        [
            c1 * L_SHcoeffs[:, 7, :],
            c1 * L_SHcoeffs[:, 5, :],
            c3 * L_SHcoeffs[:, 6, :],
            c2 * L_SHcoeffs[:, 2, :],
        ],
        dim=1,
    )
    M_row4 = torch.stack(
        [
            c2 * L_SHcoeffs[:, 3, :],
            c2 * L_SHcoeffs[:, 1, :],
            c2 * L_SHcoeffs[:, 2, :],
            c4 * L_SHcoeffs[:, 0, :] - c5 * L_SHcoeffs[:, 6, :],
        ],
        dim=1,
    )

    M = torch.stack([M_row1, M_row2, M_row3, M_row4], dim=1)
    total_npix = nm.size()[:3]
    ones = torch.ones(total_npix)
    nm_homo = torch.cat([nm, torch.unsqueeze(ones, dim=-1)], dim=-1)

    M = torch.unsqueeze(torch.unsqueeze(M, dim=1), dim=1)

    nm_homo = torch.unsqueeze(torch.unsqueeze(nm_homo, dim=-1), dim=-1)
    tmp = torch.sum(nm_homo * M, dim=-3)
    E = torch.sum(tmp * nm_homo[:, :, :, :, 0, :], dim=-2)

    # compute intensity by product between irradiance and albedo
    E=torch.broadcast_to(E.max(-1).values[...,None],E.shape)
    i = E * am

    i = i.permute(0, 3, 1, 2)
    return i,E.permute(0, 3, 1, 2)


    


def render_script(idx,path,hdrname = ['de_balie'],hdr_id=1,Part=False,partMask=1):
    batch_size = 1
    if Part is False:
        partMask = 0
    # Dataset loader
    transforms_ = [transforms.Resize((1024, 1024)), transforms.ToTensor()]

    dataloader = DataLoader(
        ANDataset(idx,path, transforms_=transforms_,partMask=partMask), batch_size=batch_size, shuffle=False
    )

    renderResult=[]
    ShResult=[]
    SpResult=[]
    diffuseShading=[]
    for hdrname_i in enumerate(hdrname):
        if 1:
            dat = hdrname_i[1] + '/'+hdrname_i[1]+'_2k.hdr_'+str(hdr_id)+'.txt'
            coeffs = np.loadtxt(os.path.join('./hdr/coeffs/', dat))

            L_SHcoeffs = torch.Tensor(coeffs)
            L_SHcoeffs = torch.unsqueeze(L_SHcoeffs, dim=0)
            for i, data in enumerate(dataloader):
                # Set model input
                albedo = Variable(data["albedo"]) * 0.1
                normal = Variable(data["normal"]) * 2 - 1  # xyz
                mask = Variable(data["mask"])
                normal = normal * mask
                lm = torch.zeros_like(normal)
                lm = -normal

                diffuse,shading=sh_layer(prepare_sh(albedo), prepare_sh(lm), L_SHcoeffs)
                # diffuse =torch.broadcast_to(diffuse.max(1).values,diffuse.shape)
                # shading = torch.broadcast_to(shading.max(1).values,shading.shape)
                rendered = []
                if Part:

                    for maskid in range(partMask):
                        specMask = Variable(data["partmask"][maskid])
                        # rendered.append(
                        #     (diffuse * mask +
                        #     0.005 * sp_layer(prepare_sp(lm), L_SHcoeffs, 10) * specMask)[0]
                        #     # 0.05 and 5 are S_p and \alpha predicted by the network or given by new materials
                        # )
                        rendered.append(
                            (sp_layer(prepare_sp(lm), L_SHcoeffs, 5 ) * specMask)[0]
                            # 0.05 and 5 are S_p and \alpha predicted by the network or given by new materials
                        )
                else:
                    specMask = mask
                    rendered.append(
                        (sp_layer(prepare_sp(lm), L_SHcoeffs, 5) * specMask)[0]
                        # 0.05 and 5 are S_p and \alpha predicted by the network or given by new materials
                    )

                rendersh=diffuse * mask
                # rendersp=sp_layer(prepare_sp(lm), L_SHcoeffs, 5) * specMask

                # name = data["file"]
                # name = name[0]
                # print("{}/{}_".format(output, name) + dat[0:-4] + ".png")
                # if not os.path.exists(save_dir):
                #     os.mkdir(save_dir)
                # save_image(rendered.detach().cpu().float(), "{}/{}_".format(save_dir, name) + dat[0:-4] + ".png")

        renderResult.append(rendered)
        ShResult.append(rendersh[0])
        # SpResult.append(rendersp[0])
        diffuseShading.append(shading[0])
    return renderResult,ShResult,diffuseShading
