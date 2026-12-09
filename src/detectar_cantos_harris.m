function [cantosXY, respostaR] = detectar_cantos_harris(imgRGB, opts)
% DETECTAR_CANTOS_HARRIS Detecta cantos utilizando a metodologia de Harris.
%
% Etapas implementadas:
%   1. Conversão para níveis de cinza em [0, 1]
%   2. Cálculo das derivadas espaciais Ix e Iy (operador de Sobel)
%   3. Produtos Ix^2, Iy^2 e Ix*Iy (tensor de estrutura)
%   4. Suavização com janela Gaussiana (sigma)
%   5. Resposta de Harris: R = det(M) - k * trace(M)^2
%   6. Limiarização + supressão de não-máximos local (NMS)
%
% Entradas:
%   imgRGB - Imagem RGB ou tons de cinza (uint8 ou double)
%   opts   - Struct opcional com parâmetros:
%            .k          (constante de Harris, padrão: 0.04)
%            .sigma      (desvio-padrão da Gaussiana, padrão: 1.5)
%            .limiarRel  (fração do máximo de R, padrão: 0.01)
%            .raioNMS    (raio da janela de supressão de não-máximos, padrão: 5)
%            .maxCantos  (número máximo de cantos retornados, padrão: 250)
%            .margem     (margem ignorada nas bordas em px, padrão: 15)
%
% Saídas:
%   cantosXY  - Matriz [N x 2] com coordenadas [x, y] dos cantos (ordenados por força)
%   respostaR - Mapa completo da resposta R de Harris

    if nargin < 2, opts = struct(); end
    k         = get_opt(opts, 'k', 0.04);
    sigma     = get_opt(opts, 'sigma', 1.5);
    limiarRel = get_opt(opts, 'limiarRel', 0.01);
    raioNMS   = get_opt(opts, 'raioNMS', 5);
    maxCantos = get_opt(opts, 'maxCantos', 250);
    margem    = get_opt(opts, 'margem', 15);

    % 1. Conversão para tons de cinza em double [0, 1]
    if ndims(imgRGB) == 3
        I = 0.2989 * double(imgRGB(:, :, 1)) + ...
            0.5870 * double(imgRGB(:, :, 2)) + ...
            0.1140 * double(imgRGB(:, :, 3));
    else
        I = double(imgRGB);
    end
    if max(I(:)) > 1.0
        I = I / 255.0;
    end

    % 2. Derivadas espaciais via operador de Sobel
    sobelX = [-1, 0, 1; -2, 0, 2; -1, 0, 1] / 8.0;
    sobelY = sobelX';
    Ix = conv2(I, sobelX, 'same');
    Iy = conv2(I, sobelY, 'same');

    % 3. Produtos das derivadas
    Ix2 = Ix .^ 2;
    Iy2 = Iy .^ 2;
    Ixy = Ix .* Iy;

    % 4. Suavização Gaussiana (separável 1D para máxima velocidade)
    raioG = max(1, ceil(3 * sigma));
    xG = -raioG:raioG;
    g1d = exp(-(xG .^ 2) / (2 * sigma^2));
    g1d = g1d / sum(g1d);

    Sx2 = conv2(conv2(Ix2, g1d, 'same'), g1d', 'same');
    Sy2 = conv2(conv2(Iy2, g1d, 'same'), g1d', 'same');
    Sxy = conv2(conv2(Ixy, g1d, 'same'), g1d', 'same');

    % 5. Resposta de Harris: R = det(M) - k * trace(M)^2
    detM = (Sx2 .* Sy2) - (Sxy .^ 2);
    trM  = Sx2 + Sy2;
    respostaR = detM - k * (trM .^ 2);

    % Zera margens da imagem para evitar artefatos de borda
    [H, W] = size(respostaR);
    respostaR(1:margem, :) = 0;
    respostaR((H - margem + 1):H, :) = 0;
    respostaR(:, 1:margem) = 0;
    respostaR(:, (W - margem + 1):W) = 0;

    % 6. Limiarização e Supressão de Não-Máximos (NMS)
    rMax = max(respostaR(:));
    if rMax <= 0
        cantosXY = zeros(0, 2);
        return;
    end

    limiar = limiarRel * rMax;
    maxLocal = maximo_local_2d(respostaR, raioNMS);
    mascaraCantos = (respostaR == maxLocal) & (respostaR > limiar);

    [ys, xs] = find(mascaraCantos);
    valores = respostaR(mascaraCantos);

    % Ordena do canto mais forte para o mais fraco
    [~, ordem] = sort(valores, 'descend');
    if numel(ordem) > maxCantos
        ordem = ordem(1:maxCantos);
    end

    cantosXY = [xs(ordem), ys(ordem)];
end

function out = maximo_local_2d(M, raio)
    tam = 2 * raio + 1;
    if exist('ordfilt2', 'file') == 2
        out = ordfilt2(M, tam * tam, true(tam, tam));
    else
        % Fallback puro em MATLAB (separável: máximo horizontal depois vertical)
        [H, W] = size(M);
        tmp = M;
        for d = 1:raio
            tmp(:, (1+d):W) = max(tmp(:, (1+d):W), M(:, 1:(W-d)));
            tmp(:, 1:(W-d)) = max(tmp(:, 1:(W-d)), M(:, (1+d):W));
        end
        out = tmp;
        for d = 1:raio
            out((1+d):H, :) = max(out((1+d):H, :), tmp(1:(H-d), :));
            out(1:(H-d), :) = max(out(1:(H-d), :), tmp((1+d):H, :));
        end
    end
end

function v = get_opt(s, campo, padrao)
    if isfield(s, campo) && ~isempty(s.(campo))
        v = s.(campo);
    else
        v = padrao;
    end
end
