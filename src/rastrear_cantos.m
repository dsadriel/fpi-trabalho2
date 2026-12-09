function corresp = rastrear_cantos(img1, cantos1, img2, cantos2, opts)
% RASTREAR_CANTOS Determina cantos correspondentes entre os quadros t e t+1
% e calcula os vetores de movimento (dx, dy) de cada canto.
%
% Método:
%   - Extrai descritores de patch RGB normalizados (média zero, norma unitária)
%     ao redor de cada canto detectado por Harris.
%   - Calcula a Correlação Cruzada Normalizada (ZNCC) apenas entre pares
%     dentro de um raio máximo de deslocamento (raioBusca).
%   - Aplica verificação mútua (cross-check 1-para-1) e limiar mínimo de ZNCC
%     para eliminar falsas correspondências.
%
% Entradas:
%   img1, img2       - Imagens RGB dos instantes t e t+1
%   cantos1, cantos2 - Matrizes [N x 2] com [x, y] dos cantos em t e t+1
%   opts             - Struct opcional:
%                      .raioPatch  (meia-largura do patch, padrão: 7 -> janela 15x15)
%                      .raioBusca  (deslocamento máximo em pixels, padrão: 55)
%                      .limiarZNCC (correlação mínima aceita, padrão: 0.78)
%
% Saída:
%   corresp - Struct com campos x1, y1, x2, y2, dx, dy, score, idx1, idx2

    if nargin < 5, opts = struct(); end
    raioPatch  = get_opt(opts, 'raioPatch', 7);
    raioBusca  = get_opt(opts, 'raioBusca', 55);
    limiarZNCC = get_opt(opts, 'limiarZNCC', 0.78);

    I1 = double(img1);
    I2 = double(img2);
    if max(I1(:)) > 1.0, I1 = I1 / 255.0; end
    if max(I2(:)) > 1.0, I2 = I2 / 255.0; end

    [desc1, val1] = extrair_patches_zncc(I1, cantos1, raioPatch);
    [desc2, val2] = extrair_patches_zncc(I2, cantos2, raioPatch);

    N1 = size(cantos1, 1);
    N2 = size(cantos2, 1);

    if N1 == 0 || N2 == 0
        corresp = struct('x1', [], 'y1', [], 'x2', [], 'y2', [], ...
                         'dx', [], 'dy', [], 'score', [], 'idx1', [], 'idx2', []);
        return;
    end

    % Matriz de correlação ZNCC [N1 x N2] via produto matricial
    S = desc1 * desc2';

    % Máscara de distância euclidiana máxima entre cantos candidatos
    dxMat = cantos2(:, 1)' - cantos1(:, 1);
    dyMat = cantos2(:, 2)' - cantos1(:, 2);
    distMat = hypot(dxMat, dyMat);

    invalido = (distMat > raioBusca) | (~val1) | (~val2');
    S(invalido) = -inf;

    % Verificação mútua (cross-check): i -> j e j -> i devem concordar
    [melhorScore12, melhorJ] = max(S, [], 2);
    [~, melhorI] = max(S, [], 1);

    idx1 = [];
    idx2 = [];
    scores = [];

    for i = 1:N1
        j = melhorJ(i);
        if isfinite(melhorScore12(i)) && melhorScore12(i) >= limiarZNCC && melhorI(j) == i
            idx1(end + 1, 1) = i; %#ok<AGROW>
            idx2(end + 1, 1) = j; %#ok<AGROW>
            scores(end + 1, 1) = melhorScore12(i); %#ok<AGROW>
        end
    end

    corresp.idx1  = idx1;
    corresp.idx2  = idx2;
    corresp.score = scores;
    corresp.x1    = cantos1(idx1, 1);
    corresp.y1    = cantos1(idx1, 2);
    corresp.x2    = cantos2(idx2, 1);
    corresp.y2    = cantos2(idx2, 2);
    corresp.dx    = corresp.x2 - corresp.x1;
    corresp.dy    = corresp.y2 - corresp.y1;
end

function [desc, valido] = extrair_patches_zncc(I, cantos, r)
    [H, W, C] = size(I);
    N = size(cantos, 1);
    tam = 2 * r + 1;
    dim = tam * tam * C;
    desc = zeros(N, dim);
    valido = false(N, 1);

    for i = 1:N
        x = round(cantos(i, 1));
        y = round(cantos(i, 2));
        if x - r < 1 || x + r > W || y - r < 1 || y + r > H
            continue;
        end
        patch = I((y - r):(y + r), (x - r):(x + r), :);
        v = patch(:)';
        v = v - mean(v);
        nrm = norm(v);
        if nrm > 1e-6
            desc(i, :) = v / nrm;
            valido(i) = true;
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
