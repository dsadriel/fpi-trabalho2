function [dispMap, mascaraValida] = calcular_disparidade_sad(imgEsq, imgDir, tamJanela, dMax, usarLRC, limiarLRC)
% CALCULAR_DISPARIDADE_SAD Calcula o mapa de disparidade por casamento de blocos (SAD)
% ao longo das linhas epipolares horizontais utilizando os 3 canais de cor (RGB).
%
% Entradas:
%   imgEsq    - Imagem esquerda retificada (RGB, uint8 ou double)
%   imgDir    - Imagem direita retificada  (RGB, uint8 ou double)
%   tamJanela - Tamanho da janela quadrada ímpar (ex.: 3, 7, 9)
%   dMax      - Disparidade máxima testada em pixels (ex.: 64 ou 128)
%   usarLRC   - (Opcional) true para aplicar verificação esquerda-direita (padrão: true)
%   limiarLRC - (Opcional) tolerância em pixels para consistência LRC (padrão: 2)
%
% Saídas:
%   dispMap       - Mapa de disparidade refinado (subpixel), em pixels (single)
%   mascaraValida - Máscara lógica dos pixels com correspondência confiável

    if nargin < 5 || isempty(usarLRC)
        usarLRC = true;
    end
    if nargin < 6 || isempty(limiarLRC)
        limiarLRC = 2;
    end
    if mod(tamJanela, 2) == 0 || tamJanela < 1
        error('tamJanela deve ser um inteiro ímpar positivo (ex.: 3, 5, 7, 9).');
    end

    L = im2single_compat(imgEsq);
    R = im2single_compat(imgDir);
    [H, W, ~] = size(L);

    dMax = min(dMax, W - 2);
    kernel = ones(tamJanela, tamJanela, 'single');

    % Volume de custos SAD: [H, W, dMax + 1]
    % costVol(y, x, d+1) = SAD entre janela em L(y, x) e janela em R(y, x - d)
    costVol = inf(H, W, dMax + 1, 'single');

    for d = 0:dMax
        % Diferença absoluta somada nos 3 canais RGB (aproveitando a informação de cor)
        diffRGB = sum(abs(L(:, (1 + d):W, :) - R(:, 1:(W - d), :)), 3);
        custo = conv2(diffRGB, kernel, 'same');
        costVol(:, (1 + d):W, d + 1) = custo;
    end

    % Seleção Winner-Take-All (menor custo SAD por pixel)
    [~, idxMin] = min(costVol, [], 3);
    dispMap = single(idxMin - 1);

    % Refinamento subpixel via interpolação parabólica (suaviza degraus no 3D)
    [Ygrid, Xgrid] = ndgrid(1:H, 1:W);
    mascaraMeio = (idxMin > 1) & (idxMin < (dMax + 1));
    if any(mascaraMeio(:))
        yM = Ygrid(mascaraMeio);
        xM = Xgrid(mascaraMeio);
        kM = idxMin(mascaraMeio);

        linPrev = sub2ind(size(costVol), yM, xM, kM - 1);
        linCurr = sub2ind(size(costVol), yM, xM, kM);
        linNext = sub2ind(size(costVol), yM, xM, kM + 1);

        cPrev = costVol(linPrev);
        cCurr = costVol(linCurr);
        cNext = costVol(linNext);

        denom = 2 * (cPrev - 2 * cCurr + cNext);
        delta = zeros(size(denom), 'single');
        ok = isfinite(cPrev) & isfinite(cCurr) & isfinite(cNext) & (abs(denom) > 1e-6);
        delta(ok) = (cPrev(ok) - cNext(ok)) ./ denom(ok);
        delta = max(min(delta, 0.5), -0.5);

        dispMap(mascaraMeio) = dispMap(mascaraMeio) + delta;
    end

    % Máscara inicial (ignora a borda esquerda sem sobreposição estéreo)
    mascaraValida = true(H, W);
    mascaraValida(:, 1:min(dMax, W)) = false;

    % Verificação de consistência Esquerda-Direita (LRC) para remover oclusões
    if usarLRC
        costDir = inf(H, W, dMax + 1, 'single');
        for d = 0:dMax
            costDir(:, 1:(W - d), d + 1) = costVol(:, (1 + d):W, d + 1);
        end
        [~, idxDir] = min(costDir, [], 3);
        dispDir = single(idxDir - 1);

        xMatch = round(Xgrid - dispMap);
        dentro = (xMatch >= 1) & (xMatch <= W);
        xSafe = max(min(xMatch, W), 1);
        linDir = sub2ind([H, W], Ygrid, xSafe);
        diffLR = abs(dispMap - dispDir(linDir));

        mascaraValida = mascaraValida & dentro & (diffLR <= limiarLRC) & (dispMap > 0.5);
    else
        mascaraValida = mascaraValida & (dispMap > 0.5);
    end

    % Preenchimento simples de pixels inválidos/oclusos ao longo da linha epipolar
    dispPreenchido = preencher_oclusoes_horizontal(dispMap, mascaraValida);

    % Filtro de mediana 5x5 para remover ruído impulsivo preservando bordas
    dispMap = mediana2d_compat(dispPreenchido, 5);
end

function out = im2single_compat(img)
    if isa(img, 'uint8')
        out = single(img) / 255.0;
    elseif isa(img, 'uint16')
        out = single(img) / 65535.0;
    else
        out = single(img);
        if max(out(:)) > 1.0
            out = out / 255.0;
        end
    end
end

function dispOut = preencher_oclusoes_horizontal(dispIn, mascaraValida)
    [H, W] = size(dispIn);
    dispOut = dispIn;

    for y = 1:H
        linha = dispIn(y, :);
        val = mascaraValida(y, :);
        idxVal = find(val);
        if isempty(idxVal)
            dispOut(y, :) = 1.0;
            continue;
        elseif numel(idxVal) == 1
            dispOut(y, :) = linha(idxVal);
            continue;
        end

        % Preenche pixels inválidos com o menor entre o vizinho válido à esquerda e à direita
        % (oclusões ocorrem no fundo atrás de um objeto próximo, logo tendem à menor disparidade)
        invIdx = find(~val);
        if ~isempty(invIdx)
            % Interpolação por vizinho mais próximo à esquerda e à direita
            dEsq = interp1(idxVal, double(linha(idxVal)), invIdx, 'previous', 'extrap');
            dDir = interp1(idxVal, double(linha(idxVal)), invIdx, 'next', 'extrap');
            dispOut(y, invIdx) = single(min(dEsq, dDir));
        end
    end
end

function out = mediana2d_compat(img, tam)
    if exist('medfilt2', 'file') == 2
        out = medfilt2(img, [tam, tam], 'symmetric');
    else
        % Fallback puro em MATLAB sem exigir Image Processing Toolbox
        r = floor(tam / 2);
        [H, W] = size(img);
        pad = padarray_replicado(img, r);
        pilha = zeros(H, W, tam * tam, 'single');
        c = 1;
        for dy = -r:r
            for dx = -r:r
                pilha(:, :, c) = pad((1+r+dy):(H+r+dy), (1+r+dx):(W+r+dx));
                c = c + 1;
            end
        end
        out = median(pilha, 3);
    end
end

function pad = padarray_replicado(img, r)
    [H, W] = size(img);
    idxY = [ones(1, r), 1:H, H * ones(1, r)];
    idxX = [ones(1, r), 1:W, W * ones(1, r)];
    pad = img(idxY, idxX);
end
